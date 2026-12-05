"""Optional Bayesian log-odds context refiner (image probabilities + user observations).

Many insect bite reactions look nearly identical from a photo alone (e.g., bed bug vs.
flea vs. chigger red papules). When a user optionally selects body location, sensation,
or exposure context, this transparent educational layer gently adjusts the visual model's
calibrated probabilities while preserving full visibility of the raw visual-only scores.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

# Mild, interpretable log-odds weights grounded in standard entomology/dermatology awareness
CONTEXT_WEIGHTS: Dict[str, Dict[str, Dict[str, float]]] = {
    "location": {
        "ankles_legs": {
            "flea_bite": 0.95,
            "chigger_bite": 0.90,
            "ant_bite": 0.70,
            "mosquito_bite": 0.25,
            "bed_bug_bite": -0.25,
        },
        "exposed_sleep": {
            "bed_bug_bite": 1.10,
            "mosquito_bite": 0.55,
            "spider_bite": 0.20,
            "chigger_bite": -0.35,
        },
        "waist_sock_line": {
            "chigger_bite": 1.15,
            "flea_bite": 0.65,
            "tick_bite": 0.45,
            "mosquito_bite": -0.35,
        },
        "warm_creases": {
            "tick_bite": 1.15,
            "chigger_bite": 0.65,
            "spider_bite": 0.20,
        },
        "exposed_outdoors": {
            "mosquito_bite": 0.90,
            "ant_bite": 0.50,
            "tick_bite": 0.35,
            "spider_bite": 0.25,
        },
    },
    "sensation": {
        "instant_sting_burn": {
            "ant_bite": 1.15,
            "spider_bite": 0.85,
            "mosquito_bite": -0.35,
            "bed_bug_bite": -0.45,
        },
        "intense_delayed_itch": {
            "chigger_bite": 0.95,
            "flea_bite": 0.80,
            "bed_bug_bite": 0.70,
            "mosquito_bite": 0.30,
        },
        "puffy_quick_itch": {
            "mosquito_bite": 1.05,
            "flea_bite": 0.25,
            "tick_bite": -0.35,
        },
        "tender_firm_sore": {
            "spider_bite": 1.00,
            "tick_bite": 0.75,
            "ant_bite": 0.40,
            "mosquito_bite": -0.35,
        },
        "painless_or_none": {
            "healthy_skin": 1.10,
            "tick_bite": 0.55,
            "bed_bug_bite": 0.20,
        },
    },
    "exposure": {
        "woke_up_marks": {
            "bed_bug_bite": 1.25,
            "spider_bite": 0.35,
            "mosquito_bite": 0.20,
            "chigger_bite": -0.50,
            "ant_bite": -0.50,
        },
        "pets_indoors": {
            "flea_bite": 1.20,
            "tick_bite": 0.35,
            "bed_bug_bite": 0.10,
        },
        "tall_grass_woods": {
            "tick_bite": 1.05,
            "chigger_bite": 1.05,
            "mosquito_bite": 0.45,
            "bed_bug_bite": -0.55,
        },
        "soil_mound_yard": {
            "ant_bite": 1.25,
            "chigger_bite": 0.45,
            "spider_bite": 0.30,
            "bed_bug_bite": -0.55,
        },
        "dusk_outdoor_water": {
            "mosquito_bite": 1.20,
            "ant_bite": 0.15,
            "bed_bug_bite": -0.55,
        },
    },
}


def apply_context_fusion(
    visual_probs: List[Dict[str, Any]], context: Dict[str, str] | None
) -> tuple[List[Dict[str, Any]], bool]:
    """Combine visual model probability list with optional user context selections."""
    if not context:
        return visual_probs, False

    active_keys = [
        (group, str(val).strip())
        for group, val in context.items()
        if group in CONTEXT_WEIGHTS and val and str(val).strip() in CONTEXT_WEIGHTS[group]
    ]
    if not active_keys:
        return visual_probs, False

    eps = 1e-4
    logits: Dict[str, float] = {}
    for item in visual_probs:
        cid = item["class_id"]
        p = max(eps, float(item["probability"]) / 100.0)
        score = math.log(p)
        for group, val in active_keys:
            score += CONTEXT_WEIGHTS[group][val].get(cid, 0.0)
        logits[cid] = score

    max_l = max(logits.values())
    exps = {cid: math.exp(val - max_l) for cid, val in logits.items()}
    total = sum(exps.values()) or 1.0

    refined: List[Dict[str, Any]] = []
    for item in visual_probs:
        cid = item["class_id"]
        updated = dict(item)
        updated["visual_probability"] = item["probability"]
        updated["probability"] = round((exps[cid] / total) * 100.0, 2)
        refined.append(updated)

    refined.sort(key=lambda x: x["probability"], reverse=True)
    return refined, True
