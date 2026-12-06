"""Trained Human-Skin vs. Non-Skin Out-of-Distribution (OOD) Gatekeeper.

Combines:
  1. ConvNeXt-Tiny 768-d semantic embeddings (reused with ~0ms extra backbone cost!)
  2. Top-K cosine similarity to the human-skin training embeddings
  3. Fitzpatrick I-VI inclusive YCbCr/HSV/RGB skin chromaticity & digital-graphic
     flatness features (catches screenshots, text docs, charts, walls, foliage, sky)
  4. Supervised Calibrated Binary Ensemble (Logistic Regression + Calibrated RBF-SVC)

Validation images set the threshold for screening likely human-skin photos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ.setdefault("TORCH_HOME", str(ROOT_DIR / "models" / "torch_cache"))

from ml.backbone import get_embedder
from ml.features import load_rgb_image
from ml.local_datasets import LOCAL_DATASETS_DIR, is_local_dataset, research_skin_splits

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_SKIN_GATE_PATH = ROOT_DIR / "models" / "skin_gate.joblib"
RESEARCH_MODELS_DIR = Path.home() / "BiteLens-training" / "ddi-skin-filter"


def extract_skin_color_features(pil_img: Image.Image) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract 16 Fitzpatrick I-VI inclusive skin chromaticity & digital-graphic cues."""
    img = pil_img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # 1. YCbCr inclusive skin-tone gamut (covers Fitzpatrick I through VI including deep brown)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.500 * b
    cr = 128.0 + 0.500 * r - 0.418688 * g - 0.081312 * b

    ycbcr_light_med = (y > 40) & (cb >= 75) & (cb <= 132) & (cr >= 131) & (cr <= 182)
    ycbcr_deep = (y >= 22) & (y <= 130) & (cb >= 85) & (cb <= 134) & (cr >= 129) & (cr <= 172) & (r >= g * 0.96)
    ycbcr_skin = ycbcr_light_med | ycbcr_deep

    # 2. HSV warm-skin gamut (red-orange-tan-brown tones, excluding neon & green/blue)
    rn, gn, bn = r / 255.0, g / 255.0, b / 255.0
    maxc = np.maximum(np.maximum(rn, gn), bn)
    minc = np.minimum(np.minimum(rn, gn), bn)
    delta = maxc - minc
    sat = np.where(maxc > 1e-6, delta / (maxc + 1e-6), 0.0)
    hue = np.zeros_like(maxc)
    nz = delta > 1e-6
    rm = nz & (maxc == rn)
    gm = nz & (maxc == gn) & (~rm)
    bm = nz & (~rm) & (~gm)
    hue[rm] = (((gn[rm] - bn[rm]) / (delta[rm] + 1e-6)) % 6.0) * 60.0
    hue[gm] = (((bn[gm] - rn[gm]) / (delta[gm] + 1e-6)) + 2.0) * 60.0
    hue[bm] = (((rn[bm] - gn[bm]) / (delta[bm] + 1e-6)) + 4.0) * 60.0

    hsv_skin = (((hue <= 54.0) | (hue >= 332.0)) & (sat >= 0.08) & (sat <= 0.78) & (maxc >= 0.12) & (maxc <= 0.98))
    rgb_warm = (r > 35) & (r >= g * 0.98) & (r > b * 1.05) & ((r - b) >= 8.0)

    skin_union = (ycbcr_skin & hsv_skin) | (ycbcr_skin & rgb_warm)

    # Center 60% ROI skin fraction (important when a limb has clothing/sheets around edges)
    c0, c1 = int(128 * 0.20), int(128 * 0.80)
    center_skin_ratio = float(np.mean(skin_union[c0:c1, c0:c1]))
    global_skin_ratio = float(np.mean(skin_union))
    ycbcr_ratio = float(np.mean(ycbcr_skin))
    hsv_ratio = float(np.mean(hsv_skin))

    # Non-skin color cues (foliage green, sky/water blue, neon saturation, pure white/black UI)
    green_foliage = float(np.mean((hue >= 68.0) & (hue <= 165.0) & (sat >= 0.18)))
    blue_cool = float(np.mean((hue >= 175.0) & (hue <= 275.0) & (sat >= 0.18)))
    neon_ratio = float(np.mean(sat >= 0.82))
    pure_white = float(np.mean((r > 246) & (g > 246) & (b > 246)))
    pure_black = float(np.mean((r < 12) & (g < 12) & (b < 12)))

    # Digital screenshot / graphic flatness (fraction of near-zero spatial gradient pixels)
    lum = y / 255.0
    gx = sobel(lum, axis=1)
    gy = sobel(lum, axis=0)
    gmag = np.hypot(gx, gy)
    flat_pixel_ratio = float(np.mean(gmag < 0.008))
    sharp_edge_ratio = float(np.mean(gmag > 0.35))
    lum_std = float(np.std(lum))

    # Chromatic mean/std summary
    cb_mean = float(np.mean(cb) / 255.0)
    cr_mean = float(np.mean(cr) / 255.0)
    cb_std = float(np.std(cb) / 255.0)
    cr_std = float(np.std(cr) / 255.0)

    vec = np.array(
        [
            global_skin_ratio,
            center_skin_ratio,
            ycbcr_ratio,
            hsv_ratio,
            green_foliage,
            blue_cool,
            neon_ratio,
            pure_white,
            pure_black,
            flat_pixel_ratio,
            sharp_edge_ratio,
            lum_std,
            cb_mean,
            cr_mean,
            cb_std,
            cr_std,
        ],
        dtype=np.float32,
    )
    summary = {
        "global_skin_pct": round(global_skin_ratio * 100.0, 1),
        "center_skin_pct": round(center_skin_ratio * 100.0, 1),
        "flat_graphic_pct": round(flat_pixel_ratio * 100.0, 1),
        "non_skin_color_pct": round((green_foliage + blue_cool + neon_ratio) * 100.0, 1),
    }
    return vec, summary


def _compute_knn_ood_features(
    deep_vecs: np.ndarray, ref_skin_vecs: np.ndarray, ref_centroid: np.ndarray, exclude_self: bool = False
) -> np.ndarray:
    """Compute top-10 nearest-neighbor cosine similarity & centroid similarity to real skin."""
    sims = deep_vecs @ ref_skin_vecs.T  # (N, M)
    if exclude_self:
        np.fill_diagonal(sims, -np.inf)
    k = min(10, sims.shape[1] - int(exclude_self))
    top_k = np.sort(sims, axis=1)[:, -k:]
    knn_mean = np.mean(top_k, axis=1, keepdims=True)
    knn_max = np.max(top_k, axis=1, keepdims=True)
    centroid_sim = (deep_vecs @ ref_centroid.reshape(-1, 1))
    return np.hstack([knn_mean, knn_max, centroid_sim]).astype(np.float32)


def _collect_skin_paths(dataset_dir: Path, split: str) -> List[Path]:
    sdir = dataset_dir / split
    if not sdir.is_dir():
        return []
    paths: List[Path] = []
    for cdir in sorted(p for p in sdir.iterdir() if p.is_dir()):
        for f in sorted(cdir.iterdir()):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                paths.append(f)
    return paths


def _collect_nonskin_paths(nonskin_dir: Path, split: str) -> List[Path]:
    sdir = nonskin_dir / split
    if not sdir.is_dir():
        return []
    return [f for f in sorted(sdir.iterdir()) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]


def _extract_batch(paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    embedder = get_embedder()
    pils: List[Image.Image] = []
    color_feats: List[np.ndarray] = []
    for p in paths:
        im = load_rgb_image(p)
        pils.append(im)
        cvec, _ = extract_skin_color_features(im)
        color_feats.append(cvec)
    deep = embedder.embed_pil_batch(pils, batch_size=32)
    return deep, np.vstack(color_feats)


class HumanSkinGate:
    """Runtime Human-Skin vs. Non-Skin Gatekeeper loaded alongside BitePatternPredictor."""

    def __init__(self, gate_path: Path = DEFAULT_SKIN_GATE_PATH) -> None:
        self.gate_path = Path(gate_path)
        self._artifact: Dict[str, Any] | None = None
        self._mtime: float = 0.0

    @property
    def is_ready(self) -> bool:
        return self.gate_path.is_file()

    def load(self, force: bool = False) -> None:
        if not self.gate_path.is_file():
            return
        mtime = self.gate_path.stat().st_mtime
        if force or self._artifact is None or mtime != self._mtime:
            self._artifact = joblib.load(self.gate_path)
            self._mtime = mtime

    def evaluate(self, pil_img: Image.Image, deep_vec: np.ndarray) -> Dict[str, Any]:
        """Return whether the image depicts human skin, with calibrated confidence & reason."""
        self.load()
        if self._artifact is None:
            return {"is_human_skin": True, "skin_probability": 100.0, "reason": "Skin gate not loaded"}

        ref_vecs = self._artifact["ref_skin_vecs"].astype(np.float32)
        ref_centroid = self._artifact["ref_centroid"].astype(np.float32)
        pipeline = self._artifact["pipeline"]
        threshold = float(self._artifact["threshold"])
        min_knn_ood = float(self._artifact["min_knn_ood"])

        dv = deep_vec.reshape(1, -1).astype(np.float32)
        cvec, csum = extract_skin_color_features(pil_img)
        ood = _compute_knn_ood_features(dv, ref_vecs, ref_centroid, exclude_self=False)
        X = np.hstack([dv, cvec.reshape(1, -1), ood]).astype(np.float32)

        skin_prob = float(pipeline.predict_proba(X)[0, 1])
        knn_mean = float(ood[0, 0])
        knn_max = float(ood[0, 1])

        # Dual safeguard: supervised skin classifier + out-of-distribution KNN distance guard
        passes_classifier = skin_prob >= threshold
        passes_ood = knn_mean >= min_knn_ood
        is_skin = passes_classifier and passes_ood

        if is_skin:
            reason = "Human skin surface confirmed"
        elif not passes_classifier and csum["flat_graphic_pct"] >= 35.0:
            reason = "Digital graphic, document, or screenshot detected (not human skin)"
        elif not passes_ood:
            reason = "Image content is outside human skin patterns (non-skin object or scene)"
        else:
            reason = "No human skin surface detected in photo — classified as No Bite"

        return {
            "is_human_skin": bool(is_skin),
            "skin_probability": round(skin_prob * 100.0, 2),
            "knn_skin_similarity": round(knn_mean * 100.0, 1),
            "knn_max_similarity": round(knn_max * 100.0, 1),
            "center_skin_pct": csum["center_skin_pct"],
            "global_skin_pct": csum["global_skin_pct"],
            "reason": reason,
        }


def train_skin_gate(
    dataset_dir: Path = LOCAL_DATASETS_DIR,
    nonskin_dir: Path = ROOT_DIR / "dataset" / "non_skin",
    models_dir: Path | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    local = is_local_dataset(dataset_dir)
    if models_dir is None:
        models_dir = RESEARCH_MODELS_DIR if local else DEFAULT_SKIN_GATE_PATH.parent

    ddi_counts = None
    if local:
        skin_splits, ddi_counts = research_skin_splits(dataset_dir)
        skin_tr, skin_va, skin_te = (skin_splits[split] for split in ("train", "val", "test"))
    else:
        skin_tr, skin_va, skin_te = (_collect_skin_paths(dataset_dir, split) for split in ("train", "val", "test"))

    neg_tr = _collect_nonskin_paths(nonskin_dir, "train")
    neg_va = _collect_nonskin_paths(nonskin_dir, "val")
    neg_te = _collect_nonskin_paths(nonskin_dir, "test")

    for label, root, splits in (
        ("human-skin", dataset_dir, (skin_tr, skin_va, skin_te)),
        ("non-skin", nonskin_dir, (neg_tr, neg_va, neg_te)),
    ):
        for split, paths, minimum in zip(("train", "val", "test"), splits, (3, 1, 1)):
            if len(paths) < minimum:
                raise ValueError(f"Expected at least {minimum} {label} images for '{split}' under {root}; found {len(paths)}.")

    models_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[skin_gate] Extracting features: skin(tr={len(skin_tr)}, va={len(skin_va)}, te={len(skin_te)}) "
        f"| non_skin(tr={len(neg_tr)}, va={len(neg_va)}, te={len(neg_te)})",
        flush=True,
    )

    tr_skin_d, tr_skin_c = _extract_batch(skin_tr)
    va_skin_d, va_skin_c = _extract_batch(skin_va)
    te_skin_d, te_skin_c = _extract_batch(skin_te)

    tr_neg_d, tr_neg_c = _extract_batch(neg_tr)
    va_neg_d, va_neg_c = _extract_batch(neg_va)
    te_neg_d, te_neg_c = _extract_batch(neg_te)

    # Reference skin bank & normalized centroid for OOD nearest-neighbor similarity
    ref_centroid = np.mean(tr_skin_d, axis=0)
    ref_centroid = (ref_centroid / (np.linalg.norm(ref_centroid) + 1e-8)).astype(np.float32)

    tr_skin_ood = _compute_knn_ood_features(tr_skin_d, tr_skin_d, ref_centroid, exclude_self=True)
    tr_neg_ood = _compute_knn_ood_features(tr_neg_d, tr_skin_d, ref_centroid, exclude_self=False)
    va_skin_ood = _compute_knn_ood_features(va_skin_d, tr_skin_d, ref_centroid, exclude_self=False)
    va_neg_ood = _compute_knn_ood_features(va_neg_d, tr_skin_d, ref_centroid, exclude_self=False)
    te_skin_ood = _compute_knn_ood_features(te_skin_d, tr_skin_d, ref_centroid, exclude_self=False)
    te_neg_ood = _compute_knn_ood_features(te_neg_d, tr_skin_d, ref_centroid, exclude_self=False)

    X_train = np.vstack([np.hstack([tr_skin_d, tr_skin_c, tr_skin_ood]), np.hstack([tr_neg_d, tr_neg_c, tr_neg_ood])])
    y_train = np.concatenate([np.ones(len(tr_skin_d), dtype=np.int64), np.zeros(len(tr_neg_d), dtype=np.int64)])

    X_val = np.vstack([np.hstack([va_skin_d, va_skin_c, va_skin_ood]), np.hstack([va_neg_d, va_neg_c, va_neg_ood])])
    y_val = np.concatenate([np.ones(len(va_skin_d), dtype=np.int64), np.zeros(len(va_neg_d), dtype=np.int64)])

    X_test = np.vstack([np.hstack([te_skin_d, te_skin_c, te_skin_ood]), np.hstack([te_neg_d, te_neg_c, te_neg_ood])])
    y_test = np.concatenate([np.ones(len(te_skin_d), dtype=np.int64), np.zeros(len(te_neg_d), dtype=np.int64)])

    lr = LogisticRegression(C=1.2, max_iter=600, class_weight="balanced", random_state=seed)
    svc = CalibratedClassifierCV(
        estimator=SVC(C=2.5, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed + 1),
        cv=3,
        ensemble=False,
    )
    ensemble = VotingClassifier(estimators=[("lr", lr), ("svc", svc)], voting="soft", weights=[1.0, 1.3])
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", ensemble)])

    print(f"[skin_gate] Fitting Human-Skin Gatekeeper on {X_train.shape}...", flush=True)
    pipeline.fit(X_train, y_train)

    # Calibrate threshold on validation split: prioritize >= 98.5% real human skin recall!
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    skin_val_probs = val_probs[y_val == 1]
    neg_val_probs = val_probs[y_val == 0]

    # Pick threshold maximizing balanced accuracy while keeping real-skin recall >= 98.5%
    best_th = 0.35
    best_neg_rej = -1.0
    for th in np.linspace(0.15, 0.75, 61):
        s_rec = float(np.mean(skin_val_probs >= th))
        n_rej = float(np.mean(neg_val_probs < th))
        if s_rec >= 0.985 and n_rej > best_neg_rej:
            best_neg_rej = n_rej
            best_th = float(th)

    # Conservative OOD KNN floor (0.5th percentile of real skin validation similarity minus small margin)
    min_knn_ood = float(np.percentile(va_skin_ood[:, 0], 0.5) - 0.04)

    # Evaluate combined gate (classifier + OOD floor) on held-out test set
    te_probs = pipeline.predict_proba(X_test)[:, 1]
    te_knn = X_test[:, -3]  # knn_mean column
    te_preds = ((te_probs >= best_th) & (te_knn >= min_knn_ood)).astype(np.int64)

    te_acc = float(accuracy_score(y_test, te_preds))
    te_skin_recall = float(recall_score(y_test, te_preds, pos_label=1))
    te_nonskin_reject = float(recall_score(y_test, te_preds, pos_label=0))
    te_prec = float(precision_score(y_test, te_preds, pos_label=1))
    te_auc = float(roc_auc_score(y_test, te_probs))
    cm = confusion_matrix(y_test, te_preds, labels=[0, 1]).tolist()

    elapsed = round(time.perf_counter() - t0, 2)
    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_seconds": elapsed,
        "threshold": round(best_th, 4),
        "min_knn_ood": round(min_knn_ood, 4),
        "counts": {
            "skin_train": len(skin_tr),
            "skin_val": len(skin_va),
            "skin_test": len(skin_te),
            "non_skin_train": len(neg_tr),
            "non_skin_val": len(neg_va),
            "non_skin_test": len(neg_te),
        },
        "test_metrics": {
            "accuracy": round(te_acc, 4),
            "human_skin_recall": round(te_skin_recall, 4),
            "non_skin_rejection_rate": round(te_nonskin_reject, 4),
            "human_skin_precision": round(te_prec, 4),
            "roc_auc": round(te_auc, 4),
            "confusion_matrix_nonskin_vs_skin": cm,
        },
    }

    if ddi_counts is not None:
        metrics["dataset_root"] = dataset_dir.name
        metrics["ddi_image_counts"] = ddi_counts
        metrics["purpose"] = "Nonclinical research on human-skin screening"

    artifact = {
        "pipeline": pipeline,
        "ref_skin_vecs": tr_skin_d.astype(np.float16),
        "ref_centroid": ref_centroid,
        "threshold": best_th,
        "min_knn_ood": min_knn_ood,
        "metrics": metrics,
    }
    joblib.dump(artifact, models_dir / "skin_gate.joblib")
    (models_dir / "skin_gate_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(
        f"[skin_gate] DONE in {elapsed:.1f}s | th={best_th:.2f}, min_knn={min_knn_ood:.3f} | "
        f"Test Acc={te_acc*100:.2f}% | Human-Skin Recall={te_skin_recall*100:.2f}% | "
        f"Non-Skin Reject={te_nonskin_reject*100:.2f}% | ROC-AUC={te_auc:.4f}",
        flush=True,
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the human-skin research filter from Datasets.")
    parser.add_argument("--dataset-dir", type=Path, default=LOCAL_DATASETS_DIR)
    parser.add_argument("--non-skin-dir", type=Path, default=ROOT_DIR / "dataset" / "non_skin")
    parser.add_argument("--models-dir", type=Path)
    args = parser.parse_args()
    train_skin_gate(dataset_dir=args.dataset_dir, nonskin_dir=args.non_skin_dir, models_dir=args.models_dir)
