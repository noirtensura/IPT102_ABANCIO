"""Full-Dataset Production Retraining Pipeline (100% of real bite + non-skin datasets).

Trains the final production weights on ALL splits (`train + val + test`) so zero real
labeled photos are left unused:
  1. ConvNeXt-Tiny (768-d) + Clinical Morphology (116-d) Soft-Voting Ensemble on all 1,445
     real human-skin photos (4,335 augmented views).
  2. End-to-End Fine-Tuned EfficientNet-B0 on all 1,445 real human-skin photos (14 epochs,
     cosine annealing, class-balanced label smoothing).
  3. Human-Skin vs. Non-Skin Gatekeeper on all 1,445 human-skin + all 780 non-skin images
     (2,225 total), expanding the KNN human-skin reference bank by +43.5%.

Preserves the honest, leak-free held-out benchmark metrics and validation-fitted calibration
parameters in `models/metrics.json` and `models/skin_gate_metrics.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("TORCH_HOME", str(ROOT_DIR / "models" / "torch_cache"))

from ml.backbone import get_embedder
from ml.features import get_feature_names, load_rgb_image
from ml.finetune import (
    BiteImageDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _collect_items,
    build_efficientnet_model,
)
from ml.skin_gate import (
    _collect_nonskin_paths,
    _collect_skin_paths,
    _compute_knn_ood_features,
    extract_skin_color_features,
)
from ml.train import (
    CLINICAL_WEIGHT,
    _collect_split_paths,
    _discover_classes,
    _extract_split_features,
)


def train_full_production(
    dataset_dir: Path = ROOT_DIR / "dataset",
    nonskin_dir: Path = ROOT_DIR / "dataset" / "non_skin",
    models_dir: Path = ROOT_DIR / "models",
    effnet_epochs: int = 14,
    seed: int = 42,
) -> None:
    t_total = time.perf_counter()
    models_dir.mkdir(parents=True, exist_ok=True)
    classes = _discover_classes(dataset_dir)

    # Load existing honest held-out benchmark & calibration params to preserve them
    prev_model_path = models_dir / "model.joblib"
    prev_metrics_path = models_dir / "metrics.json"
    prev_gate_path = models_dir / "skin_gate.joblib"

    prev_artifact = joblib.load(prev_model_path) if prev_model_path.is_file() else {}
    prev_metrics = json.loads(prev_metrics_path.read_text(encoding="utf-8")) if prev_metrics_path.is_file() else {}
    prev_gate = joblib.load(prev_gate_path) if prev_gate_path.is_file() else {}

    # ------------------------------------------------------------------
    # STAGE 1: ConvNeXt-Tiny + Clinical Soft-Voting Ensemble (ALL 1,445)
    # ------------------------------------------------------------------
    print("=" * 68, flush=True)
    print("[STAGE 1/3] Training ConvNeXt-Tiny + Clinical Ensemble on ALL splits", flush=True)
    print("=" * 68, flush=True)
    t1 = time.perf_counter()

    all_paths: List[Path] = []
    all_labels_list: List[np.ndarray] = []
    for split in ("train", "val", "test"):
        sp, sl = _collect_split_paths(dataset_dir, split, classes)
        all_paths.extend(sp)
        all_labels_list.append(sl)
    y_all_raw = np.concatenate(all_labels_list)
    print(f"[stage1] Total real bite photos: {len(all_paths)} across {len(classes)} classes", flush=True)

    X_deep, X_clin, y_aug = _extract_split_features(all_paths, y_all_raw, use_deep=True, augment_train=True)
    print(f"[stage1] Extracted {len(y_aug)} augmented views: deep={X_deep.shape}, clin={X_clin.shape}", flush=True)

    clin_scaler = StandardScaler()
    X_clin_std = clin_scaler.fit_transform(X_clin)
    X_clin_unit = (X_clin_std / (np.linalg.norm(X_clin_std, axis=1, keepdims=True) + 1e-8)) * CLINICAL_WEIGHT
    X_fused = np.hstack([X_deep, X_clin_unit]).astype(np.float32)

    lr = LogisticRegression(C=1.5, max_iter=1000, class_weight="balanced", random_state=seed)
    svc = CalibratedClassifierCV(
        estimator=SVC(C=2.5, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed + 1),
        cv=3,
        ensemble=False,
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 96),
        activation="relu",
        alpha=0.008,
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=180,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=14,
        random_state=seed + 2,
    )
    ensemble = VotingClassifier(
        estimators=[("lr", lr), ("svc", svc), ("mlp", mlp)],
        voting="soft",
        weights=[1.0, 1.35, 1.15],
    )
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", ensemble)])
    print(f"[stage1] Fitting Soft-Voting Ensemble on {X_fused.shape}...", flush=True)
    pipeline.fit(X_fused, y_aug)
    print(f"[stage1] DONE in {time.perf_counter() - t1:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STAGE 2: End-to-End Fine-Tuned EfficientNet-B0 (ALL 1,445 images)
    # ------------------------------------------------------------------
    print("\n" + "=" * 68, flush=True)
    print(f"[STAGE 2/3] Fine-Tuning EfficientNet-B0 on ALL {len(all_paths)} photos ({effnet_epochs} epochs)", flush=True)
    print("=" * 68, flush=True)
    t2 = time.perf_counter()

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    all_items: List[Tuple[Path, int]] = []
    for split in ("train", "val", "test"):
        all_items.extend(_collect_items(dataset_dir, split, classes))

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.72, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=18),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    train_ds = BiteImageDataset(all_items, train_tf)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)

    # Class-balanced weights
    counts = np.bincount([lbl for _, lbl in all_items], minlength=len(classes)).astype(np.float32)
    cls_weights = np.sum(counts) / (len(classes) * np.maximum(counts, 1.0))
    cls_weights_t = torch.tensor(cls_weights, dtype=torch.float32)

    model = build_efficientnet_model(num_classes=len(classes), pretrained=True)
    for name, param in model.named_parameters():
        if name.startswith(("features.5", "features.6", "features.7", "features.8", "classifier")):
            param.requires_grad = True
        else:
            param.requires_grad = False

    criterion = nn.CrossEntropyLoss(weight=cls_weights_t, label_smoothing=0.06)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=6e-4,
        weight_decay=1.5e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=effnet_epochs, eta_min=1e-5)

    for epoch in range(1, effnet_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, targets in train_loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(targets)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += len(targets)
        scheduler.step()
        print(
            f"[stage2] Epoch {epoch:02d}/{effnet_epochs} | loss={running_loss/total:.4f} | "
            f"train_acc={correct/total*100:.2f}% | {time.perf_counter() - ep_t0:.1f}s",
            flush=True,
        )

    effnet_ckpt_name = "efficientnet_b0_ft.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "full_dataset_images": len(all_items),
            "epochs": effnet_epochs,
        },
        models_dir / effnet_ckpt_name,
    )
    print(f"[stage2] Saved {effnet_ckpt_name} in {time.perf_counter() - t2:.1f}s", flush=True)

    # Save upgraded Dual-Backbone model.joblib + preserve honest held-out metrics
    now_iso = datetime.now(timezone.utc).isoformat()
    updated_metrics = dict(prev_metrics)
    updated_metrics["production_full_dataset"] = True
    updated_metrics["production_trained_at"] = now_iso
    updated_metrics["production_train_images"] = len(all_paths)
    updated_metrics["production_train_views"] = int(len(y_aug))
    updated_metrics["production_training_seconds"] = round(time.perf_counter() - t_total, 2)

    artifact = {
        "pipeline": pipeline,
        "classes": classes,
        "feature_names": get_feature_names(),
        "use_deep": True,
        "clin_scaler": clin_scaler,
        "clinical_weight": CLINICAL_WEIGHT,
        "effnet_ckpt": effnet_ckpt_name,
        "effnet_blend_weight": float(prev_artifact.get("effnet_blend_weight", 0.65)),
        "calibration_temperature": float(prev_artifact.get("calibration_temperature", 1.0)),
        "calibration_logit_bias": prev_artifact.get("calibration_logit_bias"),
        "metrics": updated_metrics,
    }
    joblib.dump(artifact, prev_model_path)
    prev_metrics_path.write_text(json.dumps(updated_metrics, indent=2), encoding="utf-8")
    print(f"[stage2] Updated {prev_model_path.name} and {prev_metrics_path.name}", flush=True)

    # ------------------------------------------------------------------
    # STAGE 3: Human-Skin vs. Non-Skin Gatekeeper (ALL 1,445 + ALL 780)
    # ------------------------------------------------------------------
    print("\n" + "=" * 68, flush=True)
    print("[STAGE 3/3] Training Human-Skin Gatekeeper on ALL 1,445 skin + ALL 780 non-skin", flush=True)
    print("=" * 68, flush=True)
    t3 = time.perf_counter()

    skin_all = (
        _collect_skin_paths(dataset_dir, "train")
        + _collect_skin_paths(dataset_dir, "val")
        + _collect_skin_paths(dataset_dir, "test")
    )
    neg_all = (
        _collect_nonskin_paths(nonskin_dir, "train")
        + _collect_nonskin_paths(nonskin_dir, "val")
        + _collect_nonskin_paths(nonskin_dir, "test")
    )

    embedder = get_embedder()

    def _embed_and_color(paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
        pils = [load_rgb_image(p) for p in paths]
        cvecs = np.vstack([extract_skin_color_features(im)[0] for im in pils])
        dvecs = embedder.embed_pil_batch(pils, batch_size=32)
        return dvecs, cvecs

    skin_d, skin_c = _embed_and_color(skin_all)
    neg_d, neg_c = _embed_and_color(neg_all)

    ref_centroid = np.mean(skin_d, axis=0)
    ref_centroid = (ref_centroid / (np.linalg.norm(ref_centroid) + 1e-8)).astype(np.float32)

    skin_ood = _compute_knn_ood_features(skin_d, skin_d, ref_centroid, exclude_self=True)
    neg_ood = _compute_knn_ood_features(neg_d, skin_d, ref_centroid, exclude_self=False)

    X_gate = np.vstack([np.hstack([skin_d, skin_c, skin_ood]), np.hstack([neg_d, neg_c, neg_ood])])
    y_gate = np.concatenate([np.ones(len(skin_d), dtype=np.int64), np.zeros(len(neg_d), dtype=np.int64)])

    gate_lr = LogisticRegression(C=1.2, max_iter=600, class_weight="balanced", random_state=seed)
    gate_svc = CalibratedClassifierCV(
        estimator=SVC(C=2.5, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed + 1),
        cv=3,
        ensemble=False,
    )
    gate_ens = VotingClassifier(estimators=[("lr", gate_lr), ("svc", gate_svc)], voting="soft", weights=[1.0, 1.3])
    gate_pipe = Pipeline([("scaler", StandardScaler()), ("clf", gate_ens)])
    print(f"[stage3] Fitting Human-Skin Gatekeeper on {X_gate.shape}...", flush=True)
    gate_pipe.fit(X_gate, y_gate)

    # Keep validation-calibrated threshold & min_knn_ood from leak-free run
    best_th = float(prev_gate.get("threshold", 0.25))
    min_knn_ood = float(prev_gate.get("min_knn_ood", 0.4117))
    gate_metrics = dict(prev_gate.get("metrics", {}))
    gate_metrics["production_full_dataset"] = True
    gate_metrics["production_trained_at"] = datetime.now(timezone.utc).isoformat()
    gate_metrics["production_skin_images"] = len(skin_all)
    gate_metrics["production_nonskin_images"] = len(neg_all)

    gate_artifact = {
        "pipeline": gate_pipe,
        "ref_skin_vecs": skin_d.astype(np.float16),
        "ref_centroid": ref_centroid,
        "threshold": best_th,
        "min_knn_ood": min_knn_ood,
        "metrics": gate_metrics,
    }
    joblib.dump(gate_artifact, prev_gate_path)
    (models_dir / "skin_gate_metrics.json").write_text(json.dumps(gate_metrics, indent=2), encoding="utf-8")
    print(f"[stage3] Saved {prev_gate_path.name} in {time.perf_counter() - t3:.1f}s", flush=True)

    print("\n" + "=" * 68, flush=True)
    print(
        f"[ALL DONE] Full-Dataset Production Training complete in {time.perf_counter() - t_total:.1f}s! "
        f"(1,445 bite photos + 780 non-skin photos)",
        flush=True,
    )
    print("=" * 68, flush=True)


if __name__ == "__main__":
    train_full_production()
