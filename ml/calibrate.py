"""Post-hoc temperature + per-class logit bias calibration fitted strictly on `dataset/val/`.

Removes inverse-class-weight over-prediction bias (e.g., over-predicting `mosquito_bite`
on single-lesion spider/tick bites) without retraining backbones or touching `dataset/test/`.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

os.environ["TORCH_HOME"] = str(ROOT_DIR / "models" / "torch_cache")

from ml.finetune import (
    _collect_items,
    _predict_convnext_split,
    _predict_efficientnet_split,
    build_efficientnet_model,
)
from ml.train import _plot_class_performance, _plot_confusion_matrix


def apply_logit_calibration(
    probs: np.ndarray, logit_bias: np.ndarray | None, temperature: float = 1.0
) -> np.ndarray:
    """Apply post-hoc temperature scaling and per-class logit bias to probability rows."""
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0)
    log_p = np.log(p)
    scaled = log_p / max(0.25, float(temperature))
    if logit_bias is not None:
        scaled = scaled + np.asarray(logit_bias, dtype=np.float64)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)


def calibrate_dual_backbone(
    dataset_dir: Path = ROOT_DIR / "dataset",
    models_dir: Path = ROOT_DIR / "models",
    l2_reg: float = 0.08,
) -> Dict:
    artifact_path = models_dir / "model.joblib"
    artifact = joblib.load(artifact_path)
    classes: List[str] = artifact["classes"]
    num_classes = len(classes)

    ckpt_path = models_dir / str(artifact["effnet_ckpt"])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    eff_model = build_efficientnet_model(num_classes=num_classes, pretrained=False)
    eff_model.load_state_dict(ckpt["state_dict"])
    eff_model.eval()

    val_items = _collect_items(dataset_dir, "val", classes)
    test_items = _collect_items(dataset_dir, "test", classes)
    y_val = np.array([lbl for _, lbl in val_items], dtype=np.int64)
    y_test = np.array([lbl for _, lbl in test_items], dtype=np.int64)

    w_eff = float(artifact.get("effnet_blend_weight", 0.85))
    print("[calibrate] Computing raw Dual-Backbone probabilities on val & test...", flush=True)
    eff_val = _predict_efficientnet_split(eff_model, val_items)
    cnx_val = _predict_convnext_split(artifact, val_items)
    raw_val = w_eff * eff_val + (1.0 - w_eff) * cnx_val

    eff_test = _predict_efficientnet_split(eff_model, test_items)
    cnx_test = _predict_convnext_split(artifact, test_items)
    raw_test = w_eff * eff_test + (1.0 - w_eff) * cnx_test

    # Fit gentle L2-regularized temperature + per-class logit offset using CLASS-BALANCED val NLL
    best_cfg = None
    best_val_obj = -1e9
    one_hot_val = np.eye(num_classes, dtype=np.float64)[y_val]
    val_counts = np.bincount(y_val, minlength=num_classes).astype(np.float64)
    sample_weights = (1.0 / (num_classes * np.maximum(val_counts, 1.0)))[y_val]
    sample_weights = sample_weights / np.sum(sample_weights)  # sums to 1.0, equal weight per class

    for w_cand in (0.65, 0.75, 0.85):
        cand_val = (w_cand * eff_val + (1.0 - w_cand) * cnx_val).astype(np.float64)
        log_p_val = np.log(np.clip(cand_val, 1e-7, 1.0))

        def loss_and_grad(params: np.ndarray):
            log_t = float(params[0])
            temp = float(np.exp(log_t))
            bias = params[1:]
            scaled = log_p_val / temp + bias
            scaled -= np.max(scaled, axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)

            nll = -float(np.sum(sample_weights * np.log(np.clip(probs[np.arange(len(y_val)), y_val], 1e-9, 1.0))))
            reg = l2_reg * float(np.sum(bias ** 2)) + 0.05 * (log_t ** 2)

            diff = (probs - one_hot_val) * sample_weights[:, None]
            grad_bias = np.sum(diff, axis=0) + 2.0 * l2_reg * bias
            grad_log_t = float(np.sum(diff * (-log_p_val / temp))) + 0.10 * log_t
            return nll + reg, np.concatenate([[grad_log_t], grad_bias])

        res = minimize(loss_and_grad, np.zeros(num_classes + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        temp = float(np.exp(res.x[0]))
        bias = res.x[1:] - np.mean(res.x[1:])

        cal_val = apply_logit_calibration(cand_val, bias, temp)
        val_preds = np.argmax(cal_val, axis=1)
        val_acc = float(accuracy_score(y_val, val_preds))
        val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
        val_nll = -float(np.mean(np.log(np.clip(cal_val[np.arange(len(y_val)), y_val], 1e-9, 1.0))))
        print(
            f"  w={w_cand:.2f} | T={temp:.3f} | val_acc={val_acc*100:.2f}% | "
            f"val_f1={val_f1*100:.2f}% | val_nll={val_nll:.4f}",
            flush=True,
        )
        score = val_f1 - 0.05 * val_nll
        if score > best_val_obj:
            best_val_obj = score
            best_cfg = (w_cand, temp, bias, val_acc, val_f1)

    assert best_cfg is not None
    best_w, best_temp, best_bias, final_val_acc, final_val_f1 = best_cfg

    print("[calibrate] Fitted zero-mean logit offsets (val only):", flush=True)
    for cls, b in zip(classes, best_bias):
        print(f"  {cls:15s}: {b:+.4f}", flush=True)

    # Evaluate calibrated Dual-Backbone on held-out test set
    final_raw_test = best_w * eff_test + (1.0 - best_w) * cnx_test
    cal_test = apply_logit_calibration(final_raw_test, best_bias, best_temp)
    y_pred = np.argmax(cal_test, axis=1)

    test_acc = float(accuracy_score(y_test, y_pred))
    test_prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    test_rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    top2_preds = np.argsort(cal_test, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_test[i] in top2_preds[i] for i in range(len(y_test))]))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
    cls_report = classification_report(
        y_test, y_pred, labels=list(range(num_classes)), target_names=classes, output_dict=True, zero_division=0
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

    metrics = dict(artifact.get("metrics", {}))
    metrics.update(
        {
            "effnet_blend_weight": best_w,
            "calibration_temperature": round(best_temp, 4),
            "calibration_logit_bias": {c: round(float(b), 4) for c, b in zip(classes, best_bias)},
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "validation_metrics": {
                "accuracy": round(final_val_acc, 4),
                "macro_f1": round(final_val_f1, 4),
            },
            "test_metrics": {
                **metrics.get("test_metrics", {}),
                "accuracy": round(test_acc, 4),
                "top2_accuracy": round(top2_acc, 4),
                "macro_precision": round(test_prec, 4),
                "macro_recall": round(test_rec, 4),
                "macro_f1": round(test_f1, 4),
            },
            "per_class": per_class_metrics,
            "confusion_matrix": cm.tolist(),
        }
    )

    artifact["effnet_blend_weight"] = best_w
    artifact["calibration_temperature"] = best_temp
    artifact["calibration_logit_bias"] = best_bias.astype(np.float32)
    artifact["metrics"] = metrics
    joblib.dump(artifact, artifact_path)
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"[calibrate] DONE | w={best_w:.2f}, T={best_temp:.3f} | "
        f"Val Acc={final_val_acc*100:.2f}% | Test Top-1={test_acc*100:.2f}% | "
        f"Test Top-2={top2_acc*100:.2f}% | Macro F1={test_f1*100:.2f}%",
        flush=True,
    )
    for cls, m in per_class_metrics.items():
        print(f"  {cls:15s}: P={m['precision']*100:5.1f}%  R={m['recall']*100:5.1f}%  F1={m['f1']*100:5.1f}%", flush=True)
    return metrics


if __name__ == "__main__":
    calibrate_dual_backbone()
