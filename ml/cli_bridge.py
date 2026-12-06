"""JSON-over-stdio bridge allowing XAMPP PHP (`api.php`) to execute the Python ML pipeline.

Reads a JSON request payload from stdin and writes a single JSON response object to stdout.
Uses the exact same trained scikit-learn model (`models/model.joblib`), SQLite database
(`data/history.db`), and upload directory (`static/uploads/`) as `app.py`.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.knowledge_base import CLASSES, CLASS_INFO, MEDICAL_DISCLAIMER

DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = ROOT_DIR / "static" / "uploads"
DB_PATH = DATA_DIR / "history.db"
MODEL_PATH = MODELS_DIR / "model.joblib"

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_SPLITS = {"train", "val", "test"}


def _is_model_ready() -> bool:
    return MODEL_PATH.is_file()


def init_storage() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_label TEXT NOT NULL,
                thumbnail_filename TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                predicted_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                confidence_level TEXT NOT NULL,
                probabilities_json TEXT NOT NULL,
                pattern_metrics_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _save_thumbnail(pil_img: Any) -> str:
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    img = img.resize((224, 224), Image.Resampling.LANCZOS)
    filename = f"scan_{uuid.uuid4().hex[:12]}.jpg"
    img.save(UPLOADS_DIR / filename, format="JPEG", quality=88)
    return filename


def _read_dataset_info() -> Dict[str, Any]:
    info_path = DATASET_DIR / "dataset_info.json"
    info: Dict[str, Any] = {}
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            info = {}

    raw_counts: Dict[str, int] = {}
    raw_total = 0
    raw_dir = DATASET_DIR / "raw"
    if raw_dir.exists():
        for cls_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
            count = sum(1 for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTS)
            raw_counts[cls_dir.name] = count
            raw_total += count

    info["raw_custom_counts"] = raw_counts
    info["raw_custom_total"] = raw_total
    return info


def _read_model_metrics() -> Dict[str, Any]:
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        return {"ready": False}
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        data["ready"] = _is_model_ready()
        mtime = int(metrics_path.stat().st_mtime)
        data["charts"] = {
            "confusion_matrix": f"models/confusion_matrix.png?v={mtime}",
            "class_performance": f"models/class_performance.png?v={mtime}",
            "feature_importance": f"models/feature_importance.png?v={mtime}",
        }
        return data
    except Exception:
        return {"ready": False}


def _list_curated_samples(per_class: int = 3) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    test_dir = DATASET_DIR / "test"
    if not test_dir.exists():
        return samples

    for cls in CLASSES:
        cls_dir = test_dir / cls
        if not cls_dir.exists():
            continue
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in ALLOWED_EXTS)
        meta = CLASS_INFO.get(cls, {})
        for idx, img_path in enumerate(imgs[:per_class]):
            samples.append(
                {
                    "class_id": cls,
                    "class_name": meta.get("name", cls),
                    "short_name": meta.get("short_name", cls),
                    "pattern_type": meta.get("pattern_type", ""),
                    "badge_color": meta.get("badge_color", "#0F766E"),
                    "sample_path": f"test/{cls}/{img_path.name}",
                    "image_url": f"dataset/test/{cls}/{img_path.name}",
                    "variant": idx + 1,
                }
            )
    return samples


def _serialize_history_row(row: sqlite3.Row) -> Dict[str, Any]:
    cls_id = row["predicted_class"]
    meta = CLASS_INFO.get(cls_id, CLASS_INFO["healthy_skin"])
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "source_label": row["source_label"],
        "thumbnail_url": f"static/uploads/{row['thumbnail_filename']}",
        "predicted_class": cls_id,
        "predicted_name": row["predicted_name"],
        "short_name": meta["short_name"],
        "badge_color": meta["badge_color"],
        "confidence": row["confidence"],
        "confidence_level": row["confidence_level"],
        "probabilities": json.loads(row["probabilities_json"]),
        "pattern_metrics": json.loads(row["pattern_metrics_json"]),
        "educational_info": meta,
    }


def handle_request(req: Dict[str, Any]) -> Dict[str, Any]:
    init_storage()
    action = str(req.get("action", "health")).strip().lower()

    if action == "health":
        ds = _read_dataset_info()
        counts = _read_model_metrics().get("dataset_counts", {})
        return {
            "http_status": 200,
            "data": {
                "status": "ok",
                "engine": "php_python_ml_bridge",
                "model_ready": _is_model_ready(),
                "dataset_images": sum(counts.get(split, 0) for split in ("train", "val", "test")) or ds.get("total_images", 0),
            },
        }

    if action == "overview":
        with _get_db() as conn:
            history_count = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
        return {
            "http_status": 200,
            "data": {
                "classes": [CLASS_INFO[c] for c in CLASSES],
                "disclaimer": MEDICAL_DISCLAIMER,
                "dataset": _read_dataset_info(),
                "model": _read_model_metrics(),
                "samples": _list_curated_samples(per_class=3),
                "history_count": history_count,
            },
        }

    if action == "predict":
        if not _is_model_ready():
            return {"http_status": 503, "data": {"error": "Model not trained yet. Run `python ml/train.py` first."}}

        from PIL import Image
        from ml.predictor import BitePatternPredictor

        predictor = BitePatternPredictor(MODEL_PATH)
        pil_img: Any = None
        source_label = str(req.get("source_label") or "Uploaded Photo")

        if req.get("image_path"):
            img_file = Path(str(req["image_path"]))
            if not img_file.is_file():
                return {"http_status": 400, "data": {"error": "Uploaded image file could not be read."}}
            try:
                pil_img = Image.open(img_file)
                pil_img.load()
            except Exception:
                return {"http_status": 400, "data": {"error": "Invalid or corrupted image file."}}

        elif req.get("sample_path"):
            sample_rel = str(req["sample_path"]).strip().replace("\\", "/")
            parts = sample_rel.split("/")
            if len(parts) != 3 or parts[0] not in ALLOWED_SPLITS:
                return {"http_status": 400, "data": {"error": "Invalid dataset sample path."}}
            sample_file = (DATASET_DIR / parts[0] / parts[1] / parts[2]).resolve()
            if not str(sample_file).startswith(str(DATASET_DIR.resolve())) or not sample_file.is_file():
                return {"http_status": 404, "data": {"error": "Dataset sample not found."}}
            pil_img = Image.open(sample_file)
            pil_img.load()
            source_label = f"Dataset Sample ({parts[2]})"
        else:
            return {"http_status": 400, "data": {"error": "Please upload an image or pick a dataset sample."}}

        assert pil_img is not None
        context = req.get("context") if isinstance(req.get("context"), dict) else None
        result = predictor.predict(pil_img, context=context)
        thumb_filename = _save_thumbnail(pil_img)
        now_iso = datetime.now(timezone.utc).isoformat()

        with _get_db() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, source_label, thumbnail_filename,
                    predicted_class, predicted_name, confidence, confidence_level,
                    probabilities_json, pattern_metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    source_label,
                    thumb_filename,
                    result["predicted_class"],
                    result["predicted_name"],
                    result["confidence"],
                    result["confidence_level"],
                    json.dumps(result["probabilities"]),
                    json.dumps(result["pattern_metrics"]),
                ),
            )
            history_id = cursor.lastrowid
            conn.commit()

        result["history_id"] = history_id
        result["created_at"] = now_iso
        result["source_label"] = source_label
        result["thumbnail_url"] = f"static/uploads/{thumb_filename}"
        result["engine"] = "PHP + Python ML Ensemble"
        return {"http_status": 200, "data": result}

    if action == "history":
        category = str(req.get("category", "all")).strip()
        search = str(req.get("search", "")).strip().lower()
        limit = min(int(req.get("limit", 50)), 200)

        query = "SELECT * FROM predictions"
        params: List[Any] = []
        clauses: List[str] = []
        if category and category != "all":
            clauses.append("predicted_class = ?")
            params.append(category)
        if search:
            clauses.append("(LOWER(source_label) LIKE ? OR LOWER(predicted_name) LIKE ?)")
            params.extend([f"%{search}%", f"%{search}%"])
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with _get_db() as conn:
            rows = conn.execute(query, params).fetchall()
            total = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])

        return {"http_status": 200, "data": {"items": [_serialize_history_row(r) for r in rows], "total": total}}

    if action == "detail":
        item_id = int(req.get("id", 0))
        with _get_db() as conn:
            row = conn.execute("SELECT * FROM predictions WHERE id = ?", (item_id,)).fetchone()
        if row is None:
            return {"http_status": 404, "data": {"error": "Prediction record not found."}}
        return {"http_status": 200, "data": _serialize_history_row(row)}

    if action == "delete":
        item_id = int(req.get("id", 0))
        with _get_db() as conn:
            row = conn.execute("SELECT thumbnail_filename FROM predictions WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return {"http_status": 404, "data": {"error": "Prediction record not found."}}
            conn.execute("DELETE FROM predictions WHERE id = ?", (item_id,))
            conn.commit()
        thumb_path = UPLOADS_DIR / row["thumbnail_filename"]
        if thumb_path.is_file():
            try:
                thumb_path.unlink()
            except OSError:
                pass
        return {"http_status": 200, "data": {"deleted": item_id}}

    if action == "clear":
        with _get_db() as conn:
            rows = conn.execute("SELECT thumbnail_filename FROM predictions").fetchall()
            conn.execute("DELETE FROM predictions")
            conn.commit()
        for row in rows:
            p = UPLOADS_DIR / row["thumbnail_filename"]
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        return {"http_status": 200, "data": {"cleared": True}}

    if action == "export":
        with _get_db() as conn:
            rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ID",
                "Timestamp (UTC)",
                "Source Image",
                "Predicted Category",
                "Confidence (%)",
                "Confidence Band",
                "Detected Spots",
                "Erythema Intensity (%)",
                "Linearity Score (%)",
                "Annular Ring Score (%)",
            ]
        )
        for row in rows:
            pm = json.loads(row["pattern_metrics_json"])
            writer.writerow(
                [
                    row["id"],
                    row["created_at"],
                    row["source_label"],
                    row["predicted_name"],
                    row["confidence"],
                    row["confidence_level"],
                    pm.get("detected_peaks", ""),
                    pm.get("erythema_intensity_pct", ""),
                    pm.get("linearity_score_pct", ""),
                    pm.get("annular_ring_score_pct", ""),
                ]
            )
        return {"http_status": 200, "data": {"csv": buf.getvalue()}}

    if action == "train":
        # Redirect progress prints to stderr so stdout remains clean JSON
        with contextlib.redirect_stdout(sys.stderr):
            from ml.train import train_model

            metrics = train_model(models_dir=MODELS_DIR, seed=42)
        return {
            "http_status": 200,
            "data": {
                "status": "trained",
                "metrics": _read_model_metrics(),
                "summary": metrics["test_metrics"],
            },
        }

    return {"http_status": 400, "data": {"error": f"Unknown action '{action}'."}}


def main() -> None:
    try:
        raw_input = sys.stdin.read().strip()
        req = json.loads(raw_input) if raw_input else {"action": "health"}
        resp = handle_request(req)
    except Exception as exc:
        resp = {"http_status": 500, "data": {"error": str(exc)}}

    sys.stdout.write(json.dumps(resp))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
