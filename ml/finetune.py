"""End-to-end PyTorch fine-tuning of EfficientNet-B0 on real insect-bite photos,
fused into a Dual-Backbone Ensemble with our Hybrid ConvNeXt-Tiny + Clinical pipeline.

Trains efficiently on CPU (~3 minutes for 12 epochs) by unfreezing the top semantic
convolutional blocks (`features.5`..`features.8`) + classification head, using
edge-safe multi-crop TTA so wide landscape arm/leg photos never lose bites near edges.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

TORCH_CACHE_DIR = ROOT_DIR / "models" / "torch_cache"
TORCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)

from ml.backbone import get_embedder
from ml.features import extract_features, load_rgb_image
from ml.knowledge_base import CLASSES
from ml.train import _plot_class_performance, _plot_confusion_matrix

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BiteImageDataset(Dataset):
    def __init__(self, items: List[Tuple[Path, int]], transform) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        img = load_rgb_image(path)
        return self.transform(img), label


def _collect_items(dataset_dir: Path, split: str, classes: List[str]) -> List[Tuple[Path, int]]:
    items: List[Tuple[Path, int]] = []
    split_dir = dataset_dir / split
    if not split_dir.exists():
        return items
    for cls_idx, cls in enumerate(classes):
        cdir = split_dir / cls
        if not cdir.exists():
            continue
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() in SUPPORTED_EXTS:
                items.append((p, cls_idx))
    return items


def build_efficientnet_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_feats = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35, inplace=True),
        nn.Linear(in_feats, num_classes),
    )
    return model


def _eval_transforms():
    # View 1: full image aspect-preserved squeeze (preserves bites near wide landscape edges!)
    t_full = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    # View 2: standard center-crop close-up
    t_center = transforms.Compose(
        [
            transforms.Resize(248),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return t_full, t_center


def predict_efficientnet_tta_single(model: nn.Module, pil_img: Image.Image) -> np.ndarray:
    """Edge-safe 3-view TTA (full-frame + center-crop + mirrored full-frame) probabilities."""
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    t_full, t_center = _eval_transforms()
    batch = torch.stack([t_full(rgb), t_center(rgb), t_full(ImageOps.mirror(rgb))])
    with torch.inference_mode():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return np.mean(probs, axis=0).astype(np.float32)


def _predict_efficientnet_split(model: nn.Module, items: List[Tuple[Path, int]], batch_size: int = 32) -> np.ndarray:
    t_full, t_center = _eval_transforms()
    tensors_1, tensors_2, tensors_3 = [], [], []
    for path, _ in items:
        rgb = load_rgb_image(path)
        tensors_1.append(t_full(rgb))
        tensors_2.append(t_center(rgb))
        tensors_3.append(t_full(ImageOps.mirror(rgb)))

    def _run_list(tlist: List[torch.Tensor]) -> np.ndarray:
        outs = []
        with torch.inference_mode():
            for i in range(0, len(tlist), batch_size):
                b = torch.stack(tlist[i : i + batch_size])
                outs.append(torch.softmax(model(b), dim=1).cpu().numpy())
        return np.vstack(outs)

    p1 = _run_list(tensors_1)
    p2 = _run_list(tensors_2)
    p3 = _run_list(tensors_3)
    return ((p1 + p2 + p3) / 3.0).astype(np.float32)


def _predict_convnext_split(artifact: Dict, items: List[Tuple[Path, int]]) -> np.ndarray:
    """Compute existing ConvNeXt-Tiny + Clinical Ensemble probabilities on a split."""
    embedder = get_embedder()
    pipeline = artifact["pipeline"]
    clin_scaler = artifact.get("clin_scaler")
    clin_weight = float(artifact.get("clinical_weight", 0.30))

    pil_orig, pil_flip, clin_list = [], [], []
    for path, _ in items:
        rgb = load_rgb_image(path)
        pil_orig.append(rgb)
        pil_flip.append(ImageOps.mirror(rgb))
        clin_list.append(extract_features(rgb))

    e1 = embedder.embed_pil_batch(pil_orig, batch_size=32)
    e2 = embedder.embed_pil_batch(pil_flip, batch_size=32)
    avg = 0.5 * (e1 + e2)
    X_deep = (avg / (np.linalg.norm(avg, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

    X_clin = np.vstack(clin_list)
    X_clin_std = clin_scaler.transform(X_clin)
    X_clin_unit = (X_clin_std / (np.linalg.norm(X_clin_std, axis=1, keepdims=True) + 1e-8)) * clin_weight
    X_fused = np.hstack([X_deep, X_clin_unit]).astype(np.float32)
    return pipeline.predict_proba(X_fused).astype(np.float32)


def finetune_and_fuse(
    dataset_dir: Path = ROOT_DIR / "dataset",
    models_dir: Path = ROOT_DIR / "models",
    epochs: int = 12,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    artifact_path = models_dir / "model.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError("Base model.joblib not found. Run `python ml/train.py` first.")

    artifact = joblib.load(artifact_path)
    classes: List[str] = artifact["classes"]
    num_classes = len(classes)

    train_items = _collect_items(dataset_dir, "train", classes)
    val_items = _collect_items(dataset_dir, "val", classes)
    test_items = _collect_items(dataset_dir, "test", classes)

    print(
        f"[finetune] EfficientNet-B0 end-to-end fine-tuning on {len(train_items)} train, "
        f"{len(val_items)} val, {len(test_items)} test images ({num_classes} classes)...",
        flush=True,
    )

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.68, 1.0), ratio=(0.82, 1.22)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.ColorJitter(brightness=0.16, contrast=0.16, saturation=0.14, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )

    train_loader = DataLoader(
        BiteImageDataset(train_items, train_tf),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    model = build_efficientnet_model(num_classes=num_classes, pretrained=True)

    # Freeze early generic edge blocks (0..4); unfreeze semantic lesion blocks (5..8) + head
    for param in model.parameters():
        param.requires_grad = False
    for block_idx in (5, 6, 7, 8):
        for param in model.features[block_idx].parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Class-balanced cross-entropy with label smoothing
    counts = np.bincount([lbl for _, lbl in train_items], minlength=num_classes).astype(np.float32)
    class_weights = torch.tensor(counts.sum() / (num_classes * np.maximum(counts, 1.0)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier")]
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3.0e-4, "weight_decay": 1.5e-2},
            {"params": head_params, "lr": 2.0e-3, "weight_decay": 1.0e-2},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    y_val = np.array([lbl for _, lbl in val_items], dtype=np.int64)
    y_test = np.array([lbl for _, lbl in test_items], dtype=np.int64)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for imgs, targets in train_loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * imgs.size(0)
        scheduler.step()

        model.eval()
        val_probs = _predict_efficientnet_split(model, val_items, batch_size=32)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(y_val, val_preds))
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        ep_sec = time.perf_counter() - ep_t0
        print(
            f"[finetune] Epoch {epoch:02d}/{epochs} ({ep_sec:.1f}s) | "
            f"loss={running_loss/len(train_items):.4f} | val_acc={val_acc*100:.2f}% | val_f1={val_f1*100:.2f}%",
            flush=True,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    ft_ckpt_path = models_dir / "efficientnet_b0_ft.pt"
    torch.save(
        {
            "state_dict": best_state,
            "classes": classes,
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
        },
        ft_ckpt_path,
    )
    print(f"[finetune] Saved best EfficientNet-B0 checkpoint (epoch {best_epoch}, val_f1={best_val_f1*100:.2f}%)", flush=True)

    # Fuse Fine-Tuned EfficientNet-B0 with ConvNeXt-Tiny + Clinical Ensemble using validation split
    print("[finetune] Tuning Dual-Backbone Ensemble blend weight on validation split...", flush=True)
    eff_val_probs = _predict_efficientnet_split(model, val_items)
    cnx_val_probs = _predict_convnext_split(artifact, val_items)

    best_w = 0.55
    best_blend_score = -1.0
    for w in (0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0):
        blended = w * eff_val_probs + (1.0 - w) * cnx_val_probs
        preds = np.argmax(blended, axis=1)
        sc = float(f1_score(y_val, preds, average="macro", zero_division=0))
        acc = float(accuracy_score(y_val, preds))
        print(f"  blend w_effnet={w:.2f} -> val_acc={acc*100:.2f}%, val_f1={sc*100:.2f}%", flush=True)
        if sc > best_blend_score:
            best_blend_score = sc
            best_w = w

    final_val_probs = best_w * eff_val_probs + (1.0 - best_w) * cnx_val_probs
    final_val_preds = np.argmax(final_val_probs, axis=1)
    final_val_acc = float(accuracy_score(y_val, final_val_preds))
    final_val_f1 = float(f1_score(y_val, final_val_preds, average="macro", zero_division=0))

    # Honest evaluation on the 259 held-out test images
    print("[finetune] Evaluating Dual-Backbone Ensemble on held-out test split...", flush=True)
    eff_test_probs = _predict_efficientnet_split(model, test_items)
    cnx_test_probs = _predict_convnext_split(artifact, test_items)
    eff_only_acc = float(accuracy_score(y_test, np.argmax(eff_test_probs, axis=1)))
    cnx_only_acc = float(accuracy_score(y_test, np.argmax(cnx_test_probs, axis=1)))

    final_test_probs = best_w * eff_test_probs + (1.0 - best_w) * cnx_test_probs
    y_pred = np.argmax(final_test_probs, axis=1)

    test_acc = float(accuracy_score(y_test, y_pred))
    test_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    test_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    top2_preds = np.argsort(final_test_probs, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_test[i] in top2_preds[i] for i in range(len(y_test))]))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
    cls_report = classification_report(
        y_test,
        y_pred,
        labels=list(range(num_classes)),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class_metrics = {
        cls: {
            "precision": round(float(cls_report[cls]["precision"]), 4),
            "recall": round(float(cls_report[cls]["recall"]), 4),
            "f1": round(float(cls_report[cls]["f1-score"]), 4),
            "support": int(cls_report[cls]["support"]),
        }
        for cls in classes
    }

    _plot_confusion_matrix(cm, classes, models_dir / "confusion_matrix.png")
    _plot_class_performance(per_class_metrics, classes, models_dir / "class_performance.png")

    elapsed = round(time.perf_counter() - t0, 2)
    metrics = dict(artifact.get("metrics", {}))
    metrics.update(
        {
            "model_name": "BiteLens Dual-Backbone Ensemble (Fine-Tuned EfficientNet-B0 + ConvNeXt-Tiny + Clinical Vision)",
            "backbone": "efficientnet_b0_ft + convnext_tiny",
            "effnet_blend_weight": best_w,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_seconds": elapsed,
            "validation_metrics": {
                "accuracy": round(final_val_acc, 4),
                "macro_f1": round(final_val_f1, 4),
            },
            "test_metrics": {
                "accuracy": round(test_acc, 4),
                "top2_accuracy": round(top2_acc, 4),
                "macro_precision": round(test_prec, 4),
                "macro_recall": round(test_rec, 4),
                "macro_f1": round(test_f1, 4),
                "effnet_ft_only_accuracy": round(eff_only_acc, 4),
                "convnext_only_accuracy": round(cnx_only_acc, 4),
            },
            "per_class": per_class_metrics,
            "confusion_matrix": cm.tolist(),
        }
    )

    artifact["effnet_ckpt"] = "efficientnet_b0_ft.pt"
    artifact["effnet_blend_weight"] = best_w
    artifact["metrics"] = metrics
    joblib.dump(artifact, artifact_path)
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"[finetune] DONE in {elapsed:.1f}s | w_effnet={best_w:.2f} | "
        f"EffNet-FT Test={eff_only_acc*100:.2f}% | ConvNeXt Test={cnx_only_acc*100:.2f}% | "
        f"FUSED Val={final_val_acc*100:.2f}% | FUSED Test Top-1={test_acc*100:.2f}% | Top-2={top2_acc*100:.2f}% | Macro F1={test_f1*100:.2f}%",
        flush=True,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNet-B0 and fuse with ConvNeXt-Tiny.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    finetune_and_fuse(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)


if __name__ == "__main__":
    main()
