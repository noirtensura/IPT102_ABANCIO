"""Train, evaluate, and export the Hybrid Deep Vision + Clinical Morphology ML Model.

Architecture (when PyTorch + Torchvision are installed):
- Pretrained ConvNeXt-Tiny backbone (768-d semantic visual embeddings, locally cached in
  `models/torch_cache/` for 100% offline XAMPP/Flask inference)
- Combined with 116 domain-specific clinical dermatological features (`ml/features.py`)
- Three views per training photo, with original and mirrored views for evaluation
- Calibrated Soft-Voting Ensemble: Multinomial Logistic Regression + Calibrated RBF-SVC + MLP
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.backbone import generate_training_views, get_embedder, is_torch_available
from ml.features import extract_features, get_feature_names, load_rgb_image
from ml.knowledge_base import CLASSES, get_class_info
from ml.local_datasets import LOCAL_DATASETS_DIR, is_local_dataset, load_bite_splits

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLINICAL_WEIGHT = 0.30


def _discover_classes(dataset_dir: Path) -> List[str]:
    train_dir = dataset_dir / "train"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training folder not found at {train_dir}. "
            "Run `python scripts/import_kaggle_dataset.py` or `python scripts/prepare_dataset.py` first."
        )
    found = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    ordered = [c for c in CLASSES if c in found] + [c for c in found if c not in CLASSES]
    if len(ordered) < 2:
        raise ValueError("At least 2 class folders are required under dataset/train/.")
    return ordered


def _collect_split_paths(
    dataset_dir: Path, split_name: str, classes: List[str]
) -> Tuple[List[Path], np.ndarray]:
    paths: List[Path] = []
    labels: List[int] = []
    split_dir = dataset_dir / split_name
    if not split_dir.exists():
        return [], np.empty((0,), dtype=np.int64)

    for cls_idx, cls in enumerate(classes):
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in SUPPORTED_EXTS:
                continue
            paths.append(img_path)
            labels.append(cls_idx)
    return paths, np.array(labels, dtype=np.int64)


def _extract_split_features(
    paths: List[Path],
    labels: np.ndarray,
    use_deep: bool,
    augment_train: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_deep_or_empty, X_clinical, y_out) for a dataset split."""
    if not paths:
        return (
            np.empty((0, 768 if use_deep else 0), dtype=np.float32),
            np.empty((0, len(get_feature_names())), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    embedder = get_embedder() if use_deep else None
    deep_list: List[np.ndarray] = []
    clin_list: List[np.ndarray] = []
    y_list: List[int] = []

    if augment_train:
        pil_batch: List[Image.Image] = []
        print(f"[train] Computing augmented ConvNeXt-Tiny features for {len(paths)} training images...")
        for idx, img_path in enumerate(paths):
            try:
                pil_img = load_rgb_image(img_path)
                views = generate_training_views(pil_img)
                base_clin = extract_features(views[0])
                mirror_clin = extract_features(views[1])
                for v_i, v_img in enumerate(views):
                    pil_batch.append(v_img)
                    # Reuse base/mirror clinical vector for fast, clean multi-view pairing
                    clin_list.append(base_clin if v_i % 2 == 0 else mirror_clin)
                    y_list.append(int(labels[idx]))
            except Exception as exc:
                print(f"[warn] Skipping unreadable image {img_path}: {exc}")

            if embedder is not None and len(pil_batch) >= 96:
                deep_list.append(embedder.embed_pil_batch(pil_batch, batch_size=32))
                pil_batch.clear()
                if len(deep_list) % 5 == 0:
                    print(f"[train] Processed {idx + 1}/{len(paths)} training images.", flush=True)

        if embedder is not None and pil_batch:
            deep_list.append(embedder.embed_pil_batch(pil_batch, batch_size=32))
        deep_arr = np.vstack(deep_list) if deep_list else np.empty((len(clin_list), 0), dtype=np.float32)

        return deep_arr, np.vstack(clin_list), np.array(y_list, dtype=np.int64)

    # Validation / Test split: batched TTA (original + horizontal flip) for fast CPU inference
    pil_orig: List[Image.Image] = []
    pil_flip: List[Image.Image] = []
    for idx, img_path in enumerate(paths):
        try:
            pil_img = load_rgb_image(img_path)
            clin_list.append(extract_features(pil_img))
            if use_deep:
                pil_orig.append(pil_img)
                pil_flip.append(ImageOps.mirror(pil_img))
            y_list.append(int(labels[idx]))
        except Exception as exc:
            print(f"[warn] Skipping unreadable image {img_path}: {exc}", flush=True)

    if use_deep and embedder is not None and pil_orig:
        e1 = embedder.embed_pil_batch(pil_orig, batch_size=32)
        e2 = embedder.embed_pil_batch(pil_flip, batch_size=32)
        avg = 0.5 * (e1 + e2)
        deep_arr = (avg / (np.linalg.norm(avg, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    else:
        deep_arr = np.empty((len(clin_list), 0), dtype=np.float32)
    return deep_arr, np.vstack(clin_list), np.array(y_list, dtype=np.int64)


def _combine_features(
    X_deep: np.ndarray,
    X_clin: np.ndarray,
    clin_scaler: StandardScaler,
    fit_scaler: bool = False,
) -> np.ndarray:
    """Fuse L2-normalized deep embeddings with gently weighted standardized clinical features."""
    if fit_scaler:
        X_clin_std = clin_scaler.fit_transform(X_clin)
    else:
        X_clin_std = clin_scaler.transform(X_clin)

    if X_deep.shape[1] == 0:
        return X_clin_std.astype(np.float32)

    # Normalize clinical block to unit L2 norm per sample, then weight relative to deep embedding
    clin_norms = np.linalg.norm(X_clin_std, axis=1, keepdims=True) + 1e-8
    X_clin_unit = (X_clin_std / clin_norms) * CLINICAL_WEIGHT
    return np.hstack([X_deep, X_clin_unit]).astype(np.float32)


def _plot_confusion_matrix(cm: np.ndarray, classes: List[str], out_path: Path) -> None:
    labels = [get_class_info(c)["short_name"] for c in classes]
    n = len(labels)
    fig_w = max(7.4, n * 0.95)
    fig_h = max(6.2, n * 0.82)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(cm, interpolation="nearest", cmap="YlGn")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9, colors="#33413D")

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Actual Category",
        xlabel="Predicted Category",
        title="Held-Out Test Set Confusion Matrix",
    )
    ax.title.set_fontsize(13)
    ax.title.set_fontweight("bold")
    ax.title.set_color("#11241E")
    ax.xaxis.label.set_color("#33413D")
    ax.yaxis.label.set_color("#33413D")
    ax.tick_params(colors="#11241E", labelsize=9.5)
    plt.setp(ax.get_xticklabels(), rotation=32, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(
                j,
                i,
                str(val),
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold" if i == j else "normal",
                color="#FFFFFF" if val > thresh else "#11241E",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#DCE3DF")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _plot_class_performance(
    per_class_metrics: Dict[str, Dict[str, float]], classes: List[str], out_path: Path
) -> None:
    labels = [get_class_info(c)["short_name"] for c in classes]
    precision = [per_class_metrics[c]["precision"] * 100 for c in classes]
    recall = [per_class_metrics[c]["recall"] * 100 for c in classes]
    f1 = [per_class_metrics[c]["f1"] * 100 for c in classes]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(max(8.4, len(labels) * 1.05), 4.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAF9F6")

    ax.bar(x - w, precision, w, label="Precision", color="#0F766E")
    ax.bar(x, recall, w, label="Recall", color="#E0633C")
    ax.bar(x + w, f1, w, label="F1 Score", color="#0E221C")

    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", color="#33413D", fontsize=10)
    ax.set_title("Per-Category Evaluation Metrics (Held-Out Test Split)", color="#0E221C", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#0E221C", fontsize=9.5, rotation=16, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A39E")
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8E5", fontsize=9, loc="lower right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_edgecolor("#CFD8D4")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _plot_feature_importance(
    importances: np.ndarray, feature_names: List[str], out_path: Path, top_k: int = 12
) -> List[Dict[str, float]]:
    idx = np.argsort(importances)[::-1][:top_k]
    top_names = [feature_names[i].replace("_", " ").title() for i in idx]
    top_vals = [float(importances[i]) for i in idx]

    fig, ax = plt.subplots(figsize=(7.8, 4.7), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAF9F6")

    y_pos = np.arange(len(top_names))[::-1]
    ax.barh(y_pos, [v * 100 for v in top_vals], color="#0F766E", height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=9, color="#0E221C")
    ax.set_xlabel("Relative Clinical Feature Importance (%)", color="#33413D", fontsize=9.5)
    ax.set_title("Top Discriminative Dermatological Vision Features", color="#0E221C", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A39E")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_edgecolor("#CFD8D4")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    return [{"feature": feature_names[i], "importance": round(float(importances[i]), 5)} for i in idx]


def train_model(
    dataset_dir: Path = LOCAL_DATASETS_DIR,
    models_dir: Path = ROOT_DIR / "models",
    seed: int = 42,
) -> Dict:
    t0 = time.perf_counter()
    models_dir.mkdir(parents=True, exist_ok=True)
    feature_names = get_feature_names()
    use_deep = is_torch_available()
    source_splits = None
    if is_local_dataset(dataset_dir):
        splits = load_bite_splits(dataset_dir)
        training_labels = {image.label for image in splits["train"]}
        classes = [label for label in CLASSES if label in training_labels]
        if len(classes) < 2 or any(image.label not in training_labels for images in splits.values() for image in images):
            raise ValueError("Every bite category needs training images after deduplication, with at least two categories total.")
        class_indices = {label: i for i, label in enumerate(classes)}
        (train_paths, y_train_raw), (val_paths, y_val_raw), (test_paths, y_test_raw) = (
            ([image.path for image in images], np.asarray([class_indices[image.label] for image in images], dtype=np.int64))
            for images in splits.values()
        )
        source_splits = {
            source: {split: sum(image.source == source for image in images) for split, images in splits.items()}
            for source in sorted({image.source for images in splits.values() for image in images})
        }
        print(f"[train] Retained local images by source: {source_splits}")
    else:
        classes = _discover_classes(dataset_dir)
        train_paths, y_train_raw = _collect_split_paths(dataset_dir, "train", classes)
        val_paths, y_val_raw = _collect_split_paths(dataset_dir, "val", classes)
        test_paths, y_test_raw = _collect_split_paths(dataset_dir, "test", classes)

    print(f"[train] Discovered {len(classes)} classes: {classes}")
    print(f"[train] Pipeline mode: {'Hybrid ConvNeXt-Tiny + Clinical Vision' if use_deep else 'Clinical Vision Ensemble'}")

    if not train_paths:
        raise ValueError("No training images found in dataset/train/.")

    print(f"[train] Raw split sizes: train={len(train_paths)}, val={len(val_paths)}, test={len(test_paths)}")

    X_tr_deep, X_tr_clin, y_train = _extract_split_features(
        train_paths, y_train_raw, use_deep=use_deep, augment_train=use_deep
    )
    X_va_deep, X_va_clin, y_val = _extract_split_features(
        val_paths, y_val_raw, use_deep=use_deep, augment_train=False
    )
    X_te_deep, X_te_clin, y_test = _extract_split_features(
        test_paths, y_test_raw, use_deep=use_deep, augment_train=False
    )

    clin_scaler = StandardScaler()
    X_train = _combine_features(X_tr_deep, X_tr_clin, clin_scaler, fit_scaler=True)
    X_val = _combine_features(X_va_deep, X_va_clin, clin_scaler, fit_scaler=False) if len(y_val) else np.empty((0, X_train.shape[1]), dtype=np.float32)
    X_test = _combine_features(X_te_deep, X_te_clin, clin_scaler, fit_scaler=False) if len(y_test) else np.empty((0, X_train.shape[1]), dtype=np.float32)

    print(f"[train] Feature matrix ready: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    if use_deep:
        # Select optimal LogisticRegression regularization on validation split if available
        best_c = 1.5
        if len(y_val) > 0:
            best_val_s = -1.0
            for c_val in (0.3, 1.0, 2.5):
                probe = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("lr", LogisticRegression(C=c_val, max_iter=500, class_weight="balanced", random_state=seed)),
                    ]
                )
                probe.fit(X_train, y_train)
                sc = float(accuracy_score(y_val, probe.predict(X_val)))
                if sc > best_val_s:
                    best_val_s = sc
                    best_c = c_val
            print(f"[train] Tuned LogisticRegression C={best_c} (val probe acc={best_val_s*100:.2f}%)")

        lr = LogisticRegression(
            C=best_c,
            max_iter=800,
            class_weight="balanced",
            random_state=seed,
        )
        svc = CalibratedClassifierCV(
            estimator=SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed + 1),
            cv=3,
            ensemble=False,
        )
        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 96),
            activation="relu",
            alpha=0.06,
            learning_rate_init=1e-3,
            batch_size=64,
            max_iter=90,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=seed + 2,
        )

        ensemble = VotingClassifier(
            estimators=[("lr", lr), ("svc", svc), ("mlp", mlp)],
            voting="soft",
            weights=[1.1, 1.4, 1.1],
        )
        model_display_name = "BiteLens Hybrid ConvNeXt-Tiny + Clinical Vision Ensemble (LR + RBF-SVC + MLP)"
    else:
        rf = RandomForestClassifier(n_estimators=260, random_state=seed, n_jobs=-1)
        et = ExtraTreesClassifier(n_estimators=260, random_state=seed + 1, n_jobs=-1)
        svc = CalibratedClassifierCV(
            estimator=SVC(C=4.5, kernel="rbf", gamma="scale", random_state=seed + 2),
            cv=3,
            ensemble=False,
        )
        ensemble = VotingClassifier(
            estimators=[("rf", rf), ("et", et), ("svc", svc)],
            voting="soft",
            weights=[1.2, 1.1, 1.3],
        )
        model_display_name = "BiteLens Clinical Vision Ensemble (RF + ExtraTrees + Calibrated RBF-SVC)"

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", ensemble),
        ]
    )

    print(f"[train] Fitting {model_display_name}...")
    pipeline.fit(X_train, y_train)

    # Validation split evaluation
    val_accuracy = None
    val_f1 = None
    if len(y_val) > 0:
        y_val_pred = pipeline.predict(X_val)
        val_accuracy = float(accuracy_score(y_val, y_val_pred))
        val_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))

    # Held-out test evaluation
    X_eval, y_eval, eval_split_name = (X_test, y_test, "test") if len(y_test) > 0 else (X_val, y_val, "val")
    if len(y_eval) == 0:
        X_eval, y_eval, eval_split_name = X_train, y_train, "train"

    y_pred = pipeline.predict(X_eval)
    y_prob = pipeline.predict_proba(X_eval)
    test_acc = float(accuracy_score(y_eval, y_pred))
    test_prec = float(precision_score(y_eval, y_pred, average="macro", zero_division=0))
    test_rec = float(recall_score(y_eval, y_pred, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_eval, y_pred, average="macro", zero_division=0))

    # Top-2 accuracy (especially meaningful on visually overlapping real insect bites)
    top2_preds = np.argsort(y_prob, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_eval[i] in top2_preds[i] for i in range(len(y_eval))]))

    cm = confusion_matrix(y_eval, y_pred, labels=list(range(len(classes))))
    cls_report = classification_report(
        y_eval,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        r = cls_report[cls]
        per_class_metrics[cls] = {
            "precision": round(float(r["precision"]), 4),
            "recall": round(float(r["recall"]), 4),
            "f1": round(float(r["f1-score"]), 4),
            "support": int(r["support"]),
        }

    # Clinical interpretability chart (auxiliary ExtraTrees on the 116 dermatological features)
    aux_et = ExtraTreesClassifier(n_estimators=180, random_state=seed, n_jobs=-1)
    aux_et.fit(X_tr_clin, y_train)

    _plot_confusion_matrix(cm, classes, models_dir / "confusion_matrix.png")
    _plot_class_performance(per_class_metrics, classes, models_dir / "class_performance.png")
    top_features = _plot_feature_importance(aux_et.feature_importances_, feature_names, models_dir / "feature_importance.png")

    elapsed = round(time.perf_counter() - t0, 2)

    metrics = {
        "model_name": model_display_name,
        "backbone": "convnext_tiny" if use_deep else "clinical_handcrafted",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_seconds": elapsed,
        "feature_count": int(X_train.shape[1]),
        "deep_feature_count": int(X_tr_deep.shape[1]),
        "clinical_feature_count": int(X_tr_clin.shape[1]),
        "classes": classes,
        "dataset_counts": {
            "train": int(len(train_paths)),
            "train_augmented_views": int(len(y_train)),
            "val": int(len(val_paths)),
            "test": int(len(test_paths)),
        },
        "eval_split": eval_split_name,
        "validation_metrics": {
            "accuracy": round(val_accuracy, 4) if val_accuracy is not None else None,
            "macro_f1": round(val_f1, 4) if val_f1 is not None else None,
        },
        "test_metrics": {
            "accuracy": round(test_acc, 4),
            "top2_accuracy": round(top2_acc, 4),
            "macro_precision": round(test_prec, 4),
            "macro_recall": round(test_rec, 4),
            "macro_f1": round(test_f1, 4),
        },
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "top_features": top_features,
    }
    if source_splits is not None:
        metrics["dataset_root"] = dataset_dir.name
        metrics["dataset_sources"] = source_splits

    artifact = {
        "pipeline": pipeline,
        "clin_scaler": clin_scaler,
        "use_deep": use_deep,
        "backbone": "convnext_tiny" if use_deep else None,
        "clinical_weight": CLINICAL_WEIGHT,
        "classes": classes,
        "feature_names": feature_names,
        "metrics": metrics,
    }
    joblib.dump(artifact, models_dir / "model.joblib")
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"[train] Complete in {elapsed:.2f}s | "
        f"Val Acc: {(val_accuracy or 0)*100:.2f}% | "
        f"Test Top-1 Acc: {test_acc*100:.2f}% | Test Top-2 Acc: {top2_acc*100:.2f}% | Macro F1: {test_f1*100:.2f}%"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Insect Bite Pattern Recognition ML model.")
    parser.add_argument("--dataset-dir", type=Path, default=LOCAL_DATASETS_DIR)
    parser.add_argument("--models-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_model(dataset_dir=args.dataset_dir, models_dir=args.models_dir, seed=args.seed)


if __name__ == "__main__":
    main()
