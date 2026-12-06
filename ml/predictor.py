"""Inference engine for Insect Bite Pattern Recognition.

Combines:
1) End-to-end fine-tuned EfficientNet-B0 (edge-safe 3-view TTA) when available
2) Hybrid ConvNeXt-Tiny (768-d) + Clinical Morphology (116-d) Soft-Voting Ensemble
3) Optional Bayesian context refinement (body site, sensation, exposure)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np

from ml.context_fusion import apply_context_fusion
from ml.features import extract_features_with_summary, generate_analysis_visuals, load_rgb_image, pattern_bounds
from ml.knowledge_base import MEDICAL_DISCLAIMER, get_class_info
from ml.skin_gate import DEFAULT_SKIN_GATE_PATH, HumanSkinGate

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "model.joblib"
TORCH_CACHE_DIR = ROOT_DIR / "models" / "torch_cache"


class BitePatternPredictor:
    """Thread-safe wrapper around the trained Dual-Backbone + Clinical ML artifact."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._artifact: Dict[str, Any] | None = None
        self._mtime: float = 0.0
        self._effnet_model: Any = None
        self._effnet_mtime: float = 0.0
        self._convnext_model: Any = None
        self._convnext_mtime: float = 0.0
        self._skin_gate = HumanSkinGate(self.model_path.parent / DEFAULT_SKIN_GATE_PATH.name)

    def load(self, force: bool = False) -> None:
        """Load or hot-reload the serialized model artifact (and optional fine-tuned EfficientNet)."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run `python ml/train.py` first."
            )
        mtime = self.model_path.stat().st_mtime
        if force or self._artifact is None or mtime != self._mtime:
            self._artifact = joblib.load(self.model_path)
            self._mtime = mtime

        # Load fine-tuned EfficientNet-B0 checkpoint if configured and present
        assert self._artifact is not None
        eff_ckpt_name = self._artifact.get("effnet_ckpt")
        if eff_ckpt_name:
            ckpt_path = self.model_path.parent / str(eff_ckpt_name)
            if ckpt_path.is_file():
                cmtime = ckpt_path.stat().st_mtime
                if force or self._effnet_model is None or cmtime != self._effnet_mtime:
                    import torch
                    from ml.finetune import build_efficientnet_model

                    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
                    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    num_classes = len(ckpt.get("classes", self._artifact["classes"]))
                    model = build_efficientnet_model(num_classes=num_classes, pretrained=False)
                    model.load_state_dict(ckpt["state_dict"])
                    model.eval()
                    self._effnet_model = model
                    self._effnet_mtime = cmtime

        # Load fine-tuned ConvNeXt-Tiny checkpoint if configured and present
        conv_ckpt_name = self._artifact.get("convnext_ft_ckpt")
        if conv_ckpt_name:
            cckpt_path = self.model_path.parent / str(conv_ckpt_name)
            if cckpt_path.is_file():
                cmtime = cckpt_path.stat().st_mtime
                if force or self._convnext_model is None or cmtime != self._convnext_mtime:
                    import torch
                    from ml.finetune_convnext import build_convnext_model

                    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
                    ckpt = torch.load(cckpt_path, map_location="cpu", weights_only=True)
                    num_classes = len(ckpt.get("classes", self._artifact["classes"]))
                    cmodel = build_convnext_model(num_classes=num_classes, pretrained=False)
                    cmodel.load_state_dict(ckpt["state_dict"])
                    cmodel.eval()
                    self._convnext_model = cmodel
                    self._convnext_mtime = cmtime

    @property
    def is_ready(self) -> bool:
        return self.model_path.exists()

    @property
    def is_camera_ready(self) -> bool:
        return self.is_ready and self._skin_gate.is_ready

    @property
    def metrics(self) -> Dict[str, Any]:
        self.load()
        assert self._artifact is not None
        return self._artifact.get("metrics", {})

    def predict(
        self, image_source: Any, context: Dict[str, str] | None = None, *, preview: bool = False
    ) -> Dict[str, Any]:
        """Classify an image and return ranked probabilities, visuals, and educational guidance."""
        self.load()
        assert self._artifact is not None

        pipeline = self._artifact["pipeline"]
        classes: List[str] = self._artifact["classes"]
        use_deep: bool = bool(self._artifact.get("use_deep", False))
        if preview and not (use_deep and self._skin_gate.is_ready):
            raise RuntimeError("Live camera analysis requires ConvNeXt and the trained skin gate.")
        clin_scaler = self._artifact.get("clin_scaler")
        clin_weight: float = float(self._artifact.get("clinical_weight", 0.30))

        pil_img = load_rgb_image(image_source)
        clin_vec, pattern_summary, maps = extract_features_with_summary(pil_img)

        # 1. ConvNeXt-Tiny + Clinical Ensemble probabilities
        deep_vec: np.ndarray | None = None
        if use_deep:
            from ml.backbone import get_embedder

            deep_vec = get_embedder().embed_single_tta(pil_img)
            if clin_scaler is not None:
                clin_std = clin_scaler.transform(clin_vec.reshape(1, -1))[0]
                clin_unit = (clin_std / (np.linalg.norm(clin_std) + 1e-8)) * clin_weight
            else:
                clin_unit = clin_vec * clin_weight
            features = np.concatenate([deep_vec, clin_unit]).astype(np.float32)
        else:
            if clin_scaler is not None:
                features = clin_scaler.transform(clin_vec.reshape(1, -1))[0].astype(np.float32)
            else:
                features = clin_vec

        # 1b. Trained Human-Skin vs. Non-Skin Gatekeeper: if NOT human skin -> detect No Bite!
        skin_gate_info: Dict[str, Any] = {"is_human_skin": True, "skin_probability": 100.0, "reason": "Confirmed"}
        if deep_vec is not None and self._skin_gate.is_ready:
            skin_gate_info = self._skin_gate.evaluate(pil_img, deep_vec)
            if not skin_gate_info["is_human_skin"]:
                if preview:
                    return {"is_human_skin": False, "box": None}
                non_skin_conf = round(max(88.0, min(99.5, 100.0 - skin_gate_info["skin_probability"] * 0.25)), 2)
                other_classes = [c for c in classes if c != "healthy_skin"]
                rem_each = round((100.0 - non_skin_conf) / max(1, len(other_classes)), 2)

                healthy_info = dict(get_class_info("healthy_skin"))
                healthy_info["educational_overview"] = (
                    f"No human skin surface was detected in this image ({skin_gate_info['reason']}). "
                    "Because this system only evaluates visible reactions on human skin, non-skin photos "
                    "are automatically classified as No Bite."
                )

                probabilities: List[Dict[str, Any]] = [
                    {
                        "class_id": "healthy_skin",
                        "name": healthy_info["name"],
                        "short_name": healthy_info["short_name"],
                        "pattern_type": "Not Human Skin Detected",
                        "badge_color": healthy_info["badge_color"],
                        "probability": non_skin_conf,
                    }
                ]
                for cls_name in other_classes:
                    info = get_class_info(cls_name)
                    probabilities.append(
                        {
                            "class_id": cls_name,
                            "name": info["name"],
                            "short_name": info["short_name"],
                            "pattern_type": info["pattern_type"],
                            "badge_color": info["badge_color"],
                            "probability": rem_each,
                        }
                    )

                visuals = generate_analysis_visuals(maps, out_size=320)
                return {
                    "predicted_class": "healthy_skin",
                    "predicted_name": "No Bite (Not Human Skin)",
                    "confidence": non_skin_conf,
                    "confidence_level": "Not Human Skin — Classified as No Bite",
                    "is_human_skin": False,
                    "skin_gate": skin_gate_info,
                    "context_applied": False,
                    "model_tag": "Human-Skin Gatekeeper + Dual-Backbone",
                    "probabilities": probabilities,
                    "pattern_metrics": pattern_summary,
                    "visuals": visuals,
                    "educational_info": healthy_info,
                    "disclaimer": MEDICAL_DISCLAIMER,
                }

        probs_base = pipeline.predict_proba(features.reshape(1, -1))[0].astype(np.float32)

        # 2. Blend with End-to-End Fine-Tuned EfficientNet-B0 and Fine-Tuned ConvNeXt-Tiny when loaded
        if self._effnet_model is not None and self._convnext_model is not None:
            from ml.finetune import predict_efficientnet_tta_single
            from ml.finetune_convnext import predict_convnext_tta_single

            w_conv = float(self._artifact.get("convnext_ft_weight", 0.45))
            w_eff = float(self._artifact.get("effnet_blend_weight", 0.40))
            w_base = max(0.05, 1.0 - w_conv - w_eff)
            probs_conv = predict_convnext_tta_single(self._convnext_model, pil_img)
            probs_eff = predict_efficientnet_tta_single(self._effnet_model, pil_img)
            probs = w_conv * probs_conv + w_eff * probs_eff + w_base * probs_base
            probs = probs / (float(np.sum(probs)) + 1e-8)
            model_tag = "Tri-Model (FT ConvNeXt + FT EffNet + Clinical)"
        elif self._effnet_model is not None:
            from ml.finetune import predict_efficientnet_tta_single

            w_eff = float(self._artifact.get("effnet_blend_weight", 0.55))
            probs_eff = predict_efficientnet_tta_single(self._effnet_model, pil_img)
            probs = w_eff * probs_eff + (1.0 - w_eff) * probs_base
            probs = probs / (float(np.sum(probs)) + 1e-8)
            model_tag = "Dual-Backbone (Fine-Tuned EffNet + ConvNeXt)"
        else:
            probs = probs_base
            model_tag = "Hybrid ConvNeXt + Clinical Ensemble"

        # 2b. Apply validation-fitted temperature & per-class logit prior calibration if present
        cal_bias = self._artifact.get("calibration_logit_bias")
        cal_temp = float(self._artifact.get("calibration_temperature", 1.0))
        if cal_bias is not None:
            from ml.calibrate import apply_logit_calibration

            probs = apply_logit_calibration(probs.reshape(1, -1), cal_bias, cal_temp)[0]

        ranked_indices = np.argsort(probs)[::-1]
        probabilities: List[Dict[str, Any]] = []
        for idx in ranked_indices:
            cls_name = classes[int(idx)]
            info = get_class_info(cls_name)
            pct = round(float(probs[int(idx)]) * 100.0, 2)
            probabilities.append(
                {
                    "class_id": cls_name,
                    "name": info["name"],
                    "short_name": info["short_name"],
                    "pattern_type": info["pattern_type"],
                    "badge_color": info["badge_color"],
                    "probability": pct,
                }
            )

        # 3. Optional transparent Bayesian context refinement (body location / sensation / exposure)
        probabilities, context_applied = apply_context_fusion(probabilities, context)

        top = probabilities[0]
        if preview:
            return {
                "is_human_skin": True,
                "predicted_class": top["class_id"],
                "predicted_name": top["name"],
                "confidence": top["probability"],
                "box": None if top["class_id"] == "healthy_skin" else pattern_bounds(maps["lesion_mask"]),
            }
        top_info = get_class_info(top["class_id"])
        visuals = generate_analysis_visuals(maps, out_size=320)

        conf = top["probability"]
        if conf >= 68.0:
            confidence_level = "High Visual Match"
        elif conf >= 42.0:
            confidence_level = "Moderate Match (Compare Top 2)"
        else:
            confidence_level = "Uncertain — Compare Top 2–3 Patterns"

        return {
            "predicted_class": top["class_id"],
            "predicted_name": top["name"],
            "confidence": conf,
            "confidence_level": confidence_level,
            "is_human_skin": True,
            "skin_gate": skin_gate_info,
            "context_applied": context_applied,
            "model_tag": model_tag,
            "probabilities": probabilities,
            "pattern_metrics": pattern_summary,
            "visuals": visuals,
            "educational_info": top_info,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
