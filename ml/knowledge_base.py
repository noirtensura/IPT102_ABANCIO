"""Knowledge base and metadata for all 8 insect bite categories (educational use only)."""

from __future__ import annotations

from typing import Any, Dict, List

CLASSES: List[str] = [
    "mosquito_bite",
    "flea_bite",
    "bed_bug_bite",
    "tick_bite",
    "ant_bite",
    "chigger_bite",
    "spider_bite",
    "healthy_skin",
]

MEDICAL_DISCLAIMER = (
    "Educational Use Only: This system demonstrates machine learning image pattern "
    "recognition for general skin-reaction awareness. It is NOT a medical device and "
    "does NOT provide a clinical diagnosis. Many skin conditions can appear visually "
    "similar. Always consult a qualified healthcare professional for medical advice, "
    "diagnosis, or treatment."
)

CLASS_INFO: Dict[str, Dict[str, Any]] = {
    "mosquito_bite": {
        "id": "mosquito_bite",
        "name": "Mosquito Bite",
        "short_name": "Mosquito",
        "pattern_type": "Isolated Raised Wheal",
        "badge_color": "#D95D39",
        "accent_bg": "#FDF1EC",
        "visual_signature": (
            "Typically appears as a single isolated, puffy, round or oval raised bump "
            "(wheal/papule) with a soft, diffuse pinkish-red halo of mild erythema."
        ),
        "spatial_arrangement": "Single isolated bump or widely scattered random marks.",
        "common_locations": "Exposed skin areas such as forearms, hands, neck, face, and lower legs.",
        "typical_timeline": (
            "Raised puffy bump often develops within minutes of biting, becomes firmer and "
            "itchier over 12–24 hours, and commonly fades within 2–5 days."
        ),
        "educational_overview": (
            "Mosquitoes pierce the skin to feed and introduce trace saliva proteins that "
            "trigger a localized histamine response, producing a soft swollen wheal and itching."
        ),
        "general_awareness_tips": [
            "Gently wash the skin area with mild soap and cool water.",
            "Applying a clean, cool compress for 10 minutes may help soothe mild itchiness.",
            "Avoid scratching to lower the chance of skin irritation or secondary infection.",
            "Preventive habits include window screens, protective clothing, and EPA-registered repellents.",
        ],
        "seek_care_signs": (
            "Seek medical attention if swelling spreads rapidly, redness becomes hot or tender, "
            "pus develops, or if systemic symptoms like fever, body aches, or headache appear."
        ),
    },
    "flea_bite": {
        "id": "flea_bite",
        "name": "Flea Bite",
        "short_name": "Flea",
        "pattern_type": "Irregular Cluster with Dark Punctum",
        "badge_color": "#B91C1C",
        "accent_bg": "#FEF2F2",
        "visual_signature": (
            "Small, sharply bordered reddish papules grouped in tight irregular clusters, "
            "frequently displaying a tiny darker crimson-brown pinpoint center (hemorrhagic punctum)."
        ),
        "spatial_arrangement": "Tight irregular clusters or small scattered groups of 3–8 marks.",
        "common_locations": "Lower legs, ankles, feet, calves, and occasionally waist or skin folds.",
        "typical_timeline": (
            "Itchy red spots typically emerge within hours and can remain noticeable for "
            "several days to a week, especially if scratched."
        ),
        "educational_overview": (
            "Fleas are wingless jumping insects often associated with household pets or outdoor "
            "environments. Because fleas test-feed multiple times in one area, bites often appear grouped."
        ),
        "general_awareness_tips": [
            "Clean the affected skin gently with soap and cool water.",
            "Keep nails trimmed and avoid scratching clusters to prevent skin breakdown.",
            "Wash bedding, rugs, and pet blankets in hot water if household flea exposure is suspected.",
            "Consult a veterinarian for routine flea prevention if pets live in the home.",
        ],
        "seek_care_signs": (
            "Consult a healthcare professional if bites become severely swollen, ooze fluid, "
            "show spreading warm redness, or trigger hives or allergic reactions."
        ),
    },
    "bed_bug_bite": {
        "id": "bed_bug_bite",
        "name": "Bed Bug Bite",
        "short_name": "Bed Bug",
        "pattern_type": "Linear / Zigzag Row Pattern",
        "badge_color": "#9A3412",
        "accent_bg": "#FFF7ED",
        "visual_signature": (
            "Three or more moderately raised erythematous papules arranged in a noticeable "
            "straight line or gentle zigzag trail—commonly nicknamed the 'breakfast, lunch, and dinner' pattern."
        ),
        "spatial_arrangement": "Linear row or short zigzag alignment of 3–5 evenly spaced marks.",
        "common_locations": "Skin left uncovered during sleep: shoulders, arms, neck, back, and hands.",
        "typical_timeline": (
            "Skin reactions can appear immediately or be delayed by 1–7 days after exposure, "
            "gradually resolving over 1–2 weeks."
        ),
        "educational_overview": (
            "Bed bugs feed primarily at night while a person is resting. Moving briefly along "
            "exposed skin between probes produces their characteristic aligned or clustered track."
        ),
        "general_awareness_tips": [
            "Wash the area gently with soap and water and use a cool damp cloth for comfort.",
            "Inspect mattress seams, headboards, and bed frames for signs of insects or dark specks.",
            "Launder sheets and sleeping garments using high-heat wash and dry cycles.",
            "Avoid scratching to reduce the risk of irritation or skin infection.",
        ],
        "seek_care_signs": (
            "Seek medical advice if blisters form, signs of localized infection appear, "
            "or if intense itching interferes with sleep or daily activities."
        ),
    },
    "tick_bite": {
        "id": "tick_bite",
        "name": "Tick Bite",
        "short_name": "Tick",
        "pattern_type": "Annular / Target-Like Ring",
        "badge_color": "#B45309",
        "accent_bg": "#FEF3C7",
        "visual_signature": (
            "Central small red or crusted puncture point surrounded by a localized erythematous "
            "patch or expanding concentric ring / bull's-eye target pattern."
        ),
        "spatial_arrangement": "Single focal attachment site with localized or expanding annular redness.",
        "common_locations": "Warm, tucked areas such as behind the knees, waist, armpits, groin, and scalp.",
        "typical_timeline": (
            "A small red bump may occur right away; expanding ring-like redness—when present—can "
            "develop days to weeks after tick attachment."
        ),
        "educational_overview": (
            "Ticks attach firmly to the skin while feeding in wooded, brushy, or grassy areas. "
            "While mild localized redness is common, an expanding ring rash warrants prompt medical evaluation."
        ),
        "general_awareness_tips": [
            "If an attached tick is found, remove it gently with fine-tipped tweezers close to the skin, pulling straight upward.",
            "Clean the site thoroughly with rubbing alcohol or soap and water after removal.",
            "Note the date and location of exposure and monitor the skin over the next 30 days.",
            "Check clothing and skin thoroughly after spending time in tall grass or wooded trails.",
        ],
        "seek_care_signs": (
            "Promptly consult a healthcare professional if you notice an expanding ring or target rash, "
            "fever, chills, fatigue, headache, muscle aches, or joint pain within weeks of a tick bite."
        ),
    },
    "ant_bite": {
        "id": "ant_bite",
        "name": "Ant Bite",
        "short_name": "Ant",
        "pattern_type": "Clustered Papules / Pustules",
        "badge_color": "#C2410C",
        "accent_bg": "#FFEDD5",
        "visual_signature": (
            "Multiple small red inflamed bumps grouped tightly together, often marked by "
            "tiny pale whitish or yellowish central vesicle/pustule-like domes (especially fire ants)."
        ),
        "spatial_arrangement": "Clustered semicircular or patchy group of 4–8 uniform small marks.",
        "common_locations": "Feet, ankles, toes, and lower legs—especially after stepping near outdoor soil mounds.",
        "typical_timeline": (
            "Immediate stinging or burning sensation followed by red bumps; pale central "
            "blister-like spots commonly develop within 12–24 hours and fade over 5–10 days."
        ),
        "educational_overview": (
            "Stinging ants such as fire ants grip the skin with their mandibles and deliver multiple "
            "stings in an arc or cluster, often creating small inflamed papules or white pustules."
        ),
        "general_awareness_tips": [
            "Gently wash the skin with mild soap and cool water.",
            "Apply a cool compress intermittently to ease localized stinging or swelling.",
            "Do NOT pop or squeeze pale central spots, as intact skin helps guard against infection.",
            "Wear closed shoes and watch for soil mounds in grassy or sandy outdoor areas.",
        ],
        "seek_care_signs": (
            "Seek urgent medical care immediately for signs of systemic allergic reaction "
            "(hives away from the sting, facial/throat swelling, dizziness, or breathing difficulty), "
            "or see a doctor if redness spreads or becomes increasingly painful."
        ),
    },
    "chigger_bite": {
        "id": "chigger_bite",
        "name": "Chigger Bite",
        "short_name": "Chigger",
        "pattern_type": "Dense Banded Welts & Papules",
        "badge_color": "#BE185D",
        "accent_bg": "#FCE7F3",
        "visual_signature": (
            "Dense clusters of bright red flat spots, raised papules, or small blister-like welts "
            "that commonly concentrate along tight clothing lines and skin creases."
        ),
        "spatial_arrangement": "Crowded clusters or belt-like bands of numerous small intensely red papules.",
        "common_locations": "Ankles, sock lines, waistband, behind the knees, groin, and armpits.",
        "typical_timeline": (
            "Intense itching usually starts 3–6 hours after outdoor exposure, peaks around 24–48 hours, "
            "and gradually improves over 1–2 weeks."
        ),
        "educational_overview": (
            "Chiggers are microscopic mite larvae found in tall grass, weeds, and wooded edges. "
            "They do not burrow into skin; instead, their saliva enzymes irritate surface skin cells, "
            "triggering itchy clustered red welts where clothing restricts movement."
        ),
        "general_awareness_tips": [
            "Shower promptly with soap and warm water after walking through tall grass or brush.",
            "Wash outdoor clothing in hot water to remove any lingering mites.",
            "Use cool compresses and avoid scratching to reduce the risk of skin infection.",
            "Wear long pants tucked into socks when walking through overgrown trails.",
        ],
        "seek_care_signs": (
            "Consult a healthcare provider if bites become severely swollen, painful, warm, ooze pus, "
            "or if intense itching persists beyond two weeks."
        ),
    },
    "spider_bite": {
        "id": "spider_bite",
        "name": "Spider Bite",
        "short_name": "Spider",
        "pattern_type": "Focal Erythematous Lesion / Fang Marks",
        "badge_color": "#6D28D9",
        "accent_bg": "#F3E8FF",
        "visual_signature": (
            "Usually a single localized red, swollen bump or tender plaque, occasionally with "
            "two tiny closely spaced puncture dots, a central blister, or darker central discoloration."
        ),
        "spatial_arrangement": "Typically a single isolated focal lesion rather than a multi-spot trail.",
        "common_locations": "Hands, arms, legs, feet, or areas where a spider was accidentally pressed against skin.",
        "typical_timeline": (
            "Most common spider bites cause mild localized redness and tenderness for 2–7 days; "
            "rare venomous bites can worsen over 24–72 hours and require medical care."
        ),
        "educational_overview": (
            "Most spiders are harmless and bite only defensively when trapped against skin or inside "
            "clothing or shoes. Because skin infections can mimic spider bites visually, careful monitoring is important."
        ),
        "general_awareness_tips": [
            "Wash the area thoroughly with mild soap and water.",
            "Apply a cool compress wrapped in clean cloth and elevate the limb if mildly swollen.",
            "Shake out shoes, gloves, and stored clothing before wearing.",
            "Do not cut, squeeze, or attempt to drain a swollen or blistered lesion.",
        ],
        "seek_care_signs": (
            "Seek prompt medical care if pain becomes severe, muscle cramps/abdominal pain/nausea develop, "
            "a dark or ulcerating center forms, redness spreads rapidly, or fever appears."
        ),
    },
    "healthy_skin": {
        "id": "healthy_skin",
        "name": "No Bite / Clear Skin",
        "short_name": "No Bite",
        "pattern_type": "Baseline Unaffected Skin",
        "badge_color": "#0F766E",
        "accent_bg": "#ECFDF5",
        "visual_signature": (
            "Even skin tone and continuous natural texture without localized erythematous rings, "
            "raised inflammatory wheals, or clustered bite puncta."
        ),
        "spatial_arrangement": "No inflammatory bite cluster or distinct lesion pattern detected.",
        "common_locations": "General uninvolved skin surface (control baseline category).",
        "typical_timeline": "Baseline healthy skin appearance.",
        "educational_overview": (
            "This baseline control class helps the classifier distinguish unaffected skin "
            "from visible insect-bite skin reactions, reducing false positives on clear photos."
        ),
        "general_awareness_tips": [
            "If you feel itching or discomfort despite no visible pattern, re-check in good natural lighting.",
            "Capture photos cleanly in focus, roughly 10–15 cm from the skin, without harsh glare.",
            "Some subtle early skin reactions may not be visually clear on camera.",
        ],
        "seek_care_signs": (
            "If you experience persistent pain, severe itching, rash, or unexplained symptoms "
            "even without a clearly visible pattern in the photo, consult a healthcare provider."
        ),
    },
}


def get_class_info(class_name: str) -> Dict[str, Any]:
    """Return educational metadata dictionary for a class name."""
    return CLASS_INFO.get(class_name, CLASS_INFO["healthy_skin"])
