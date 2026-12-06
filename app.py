"""BiteLens — Insect Bite Pattern Recognition & Classification System (Flask Web App).

Provides:
- Single-screen scanner (served from `index.html` by Flask and XAMPP)
- Image upload & one-click test sample classification API (with CORS for XAMPP frontend)
- Image processing visualizations (erythema heatmap & pattern geometry overlay)
- SQLite-backed prediction history with filtering, detail view, deletion, and CSV export
- Dataset inspection & on-demand model retraining endpoints
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    request,
    send_from_directory,
)
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename

from ml.knowledge_base import CLASSES, CLASS_INFO, MEDICAL_DISCLAIMER
from ml.predictor import BitePatternPredictor
from ml.train import train_model

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = ROOT_DIR / "static" / "uploads"
DB_PATH = DATA_DIR / "history.db"

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_CHARTS = {"confusion_matrix.png", "class_performance.png", "feature_importance.png"}
ALLOWED_SPLITS = {"train", "val", "test"}
CAMERA_FRAME_BYTES = 512 * 1024
CAMERA_FRAME_SIDE = 640

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

predictor = BitePatternPredictor(MODELS_DIR / "model.joblib")
train_lock = threading.Lock()
prediction_lock = threading.Lock()


@app.after_request
def add_cors_headers(response: Response) -> Response:
    """Allow local XAMPP / static web pages to connect smoothly to the Python ML API."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


def init_storage() -> None:
    """Ensure upload directory and SQLite prediction history schema exist."""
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


def _save_thumbnail(pil_img: Image.Image) -> str:
    """Save a crisp square thumbnail for prediction history display."""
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
        data["ready"] = predictor.is_ready
        mtime = int(metrics_path.stat().st_mtime)
        data["charts"] = {
            "confusion_matrix": f"/model-chart/confusion_matrix.png?v={mtime}",
            "class_performance": f"/model-chart/class_performance.png?v={mtime}",
            "feature_importance": f"/model-chart/feature_importance.png?v={mtime}",
        }
        return data
    except Exception:
        return {"ready": False}


def _list_curated_samples(per_class: int = 3) -> List[Dict[str, Any]]:
    """Return representative test images per class for one-click live demo testing."""
    samples: List[Dict[str, Any]] = []
    test_dir = DATASET_DIR / "test"
    if not test_dir.exists():
        return samples

    for cls in CLASSES:
        cls_dir = test_dir / cls
        if not cls_dir.exists():
            continue
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in ALLOWED_EXTS)
        picked = imgs[:per_class]
        meta = CLASS_INFO.get(cls, {})
        for idx, img_path in enumerate(picked):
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
        "thumbnail_url": f"/static/uploads/{row['thumbnail_filename']}",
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


@app.route("/")
def index():
    return send_from_directory(ROOT_DIR, "index.html")


@app.route("/api/health")
def api_health():
    dataset_info = _read_dataset_info()
    counts = _read_model_metrics().get("dataset_counts", {})
    return jsonify(
        {
            "status": "ok",
            "engine": "python_sklearn_ensemble",
            "model_ready": predictor.is_ready,
            "camera_ready": predictor.is_camera_ready,
            "dataset_images": sum(counts.get(split, 0) for split in ("train", "val", "test")) or dataset_info.get("total_images", 0),
        }
    )


@app.route("/api/overview")
def api_overview():
    with _get_db() as conn:
        history_count = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
    return jsonify(
        {
            "classes": [CLASS_INFO[c] for c in CLASSES],
            "disclaimer": MEDICAL_DISCLAIMER,
            "dataset": _read_dataset_info(),
            "model": _read_model_metrics(),
            "samples": _list_curated_samples(per_class=3),
            "history_count": history_count,
        }
    )


@app.route("/api/dataset-stats")
def api_dataset_stats():
    return jsonify(_read_dataset_info())


@app.route("/api/model-metrics")
def api_model_metrics():
    return jsonify(_read_model_metrics())


@app.post("/api/camera-preview")
def api_camera_preview():
    if not predictor.is_camera_ready:
        return jsonify({"error": "The live camera model is unavailable."}), 503
    if request.mimetype != "image/jpeg":
        return jsonify({"error": "Send a JPEG camera frame."}), 415
    data = request.stream.read(CAMERA_FRAME_BYTES + 1)
    if len(data) > CAMERA_FRAME_BYTES:
        return jsonify({"error": "The camera frame is too large."}), 413
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG"]) as frame:
            if frame.width > CAMERA_FRAME_SIDE or frame.height > CAMERA_FRAME_SIDE:
                return jsonify({"error": "The camera frame is too large."}), 413
            if frame.width != frame.height:
                return jsonify({"error": "Send a square camera frame."}), 422
            frame.load()
            if not prediction_lock.acquire(blocking=False):
                return jsonify({"error": "The scanner is busy."}), 429
            try:
                return jsonify(predictor.predict(frame, preview=True))
            except Exception:
                app.logger.exception("Live camera prediction failed")
                return jsonify({"error": "The live camera model is unavailable."}), 503
            finally:
                prediction_lock.release()
    except (OSError, Image.DecompressionBombError):
        return jsonify({"error": "Could not read the camera frame."}), 422


@app.route("/api/predict", methods=["POST", "OPTIONS"])
def api_predict():
    if request.method == "OPTIONS":
        return ("", 204)
    if not predictor.is_ready:
        return jsonify({"error": "Model not trained yet. Run `python ml/train.py` or click Retrain Model."}), 503

    pil_img: Image.Image | None = None
    source_label = "Uploaded Image"
    context: Dict[str, str] | None = None

    if "file" in request.files and request.files["file"].filename:
        uploaded = request.files["file"]
        clean_name = secure_filename(uploaded.filename or "upload.jpg")
        ext = Path(clean_name).suffix.lower()
        if ext and ext not in ALLOWED_EXTS:
            return jsonify({"error": f"Unsupported image format '{ext}'. Use JPG, PNG, WEBP, or BMP."}), 400
        try:
            raw_bytes = uploaded.read()
            pil_img = Image.open(io.BytesIO(raw_bytes))
            pil_img.load()
            source_label = clean_name
        except Exception:
            return jsonify({"error": "Could not decode the uploaded image file. Please try a valid photo."}), 400
        raw_ctx = request.form.get("context")
        if raw_ctx:
            try:
                parsed_ctx = json.loads(raw_ctx)
                if isinstance(parsed_ctx, dict):
                    context = parsed_ctx
            except Exception:
                context = None

    elif request.is_json:
        payload = request.get_json(silent=True) or {}
        if isinstance(payload.get("context"), dict):
            context = payload.get("context")
        sample_rel = str(payload.get("sample_path", "")).strip().replace("\\", "/")
        parts = sample_rel.split("/")
        if len(parts) != 3 or parts[0] not in ALLOWED_SPLITS:
            return jsonify({"error": "Invalid sample path."}), 400
        sample_file = (DATASET_DIR / parts[0] / parts[1] / parts[2]).resolve()
        if not str(sample_file).startswith(str(DATASET_DIR.resolve())) or not sample_file.is_file():
            return jsonify({"error": "Sample image not found."}), 404
        pil_img = Image.open(sample_file)
        pil_img.load()
        source_label = f"Dataset Sample ({parts[2]})"
    else:
        return jsonify({"error": "Please upload an image file or select a test sample."}), 400

    assert pil_img is not None
    try:
        with prediction_lock:
            result = predictor.predict(pil_img, context=context)
    except Exception as exc:
        return jsonify({"error": f"Classification failed: {exc}"}), 500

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
    result["thumbnail_url"] = f"/static/uploads/{thumb_filename}"
    result["engine"] = "Python ML Ensemble"
    return jsonify(result)


@app.route("/api/history", methods=["GET", "DELETE", "OPTIONS"])
def api_history_collection():
    if request.method == "OPTIONS":
        return ("", 204)
    if request.method == "DELETE":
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
        return jsonify({"cleared": True})

    category = request.args.get("category", "all").strip()
    search = request.args.get("search", "").strip().lower()
    limit = min(int(request.args.get("limit", 50)), 200)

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

    return jsonify({"items": [_serialize_history_row(r) for r in rows], "total": total})


@app.route("/api/history/<int:item_id>", methods=["GET", "DELETE", "OPTIONS"])
def api_history_item(item_id: int):
    if request.method == "OPTIONS":
        return ("", 204)
    if request.method == "DELETE":
        with _get_db() as conn:
            row = conn.execute("SELECT thumbnail_filename FROM predictions WHERE id = ?", (item_id,)).fetchone()
            if row is None:
                return jsonify({"error": "Prediction record not found."}), 404
            conn.execute("DELETE FROM predictions WHERE id = ?", (item_id,))
            conn.commit()

        thumb_path = UPLOADS_DIR / row["thumbnail_filename"]
        if thumb_path.is_file():
            try:
                thumb_path.unlink()
            except OSError:
                pass
        return jsonify({"deleted": item_id})

    with _get_db() as conn:
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        return jsonify({"error": "Prediction record not found."}), 404
    return jsonify(_serialize_history_row(row))


@app.route("/api/history/export", methods=["GET"])
def api_history_export():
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

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=bitelens_prediction_history.csv"},
    )


@app.route("/api/train", methods=["POST", "OPTIONS"])
def api_retrain():
    if request.method == "OPTIONS":
        return ("", 204)
    if not train_lock.acquire(blocking=False):
        return jsonify({"error": "Model training is already in progress."}), 409
    try:
        metrics = train_model(models_dir=MODELS_DIR, seed=42)
        predictor.load(force=True)
        return jsonify({"status": "trained", "metrics": _read_model_metrics(), "summary": metrics["test_metrics"]})
    except Exception as exc:
        return jsonify({"error": f"Training failed: {exc}"}), 500
    finally:
        train_lock.release()


@app.route("/dataset-image/<split>/<class_name>/<filename>")
@app.route("/dataset/<split>/<class_name>/<filename>")
def serve_dataset_image(split: str, class_name: str, filename: str):
    if split not in ALLOWED_SPLITS:
        abort(404)
    target_dir = (DATASET_DIR / split / class_name).resolve()
    if not str(target_dir).startswith(str(DATASET_DIR.resolve())) or not target_dir.is_dir():
        abort(404)
    return send_from_directory(target_dir, filename)


@app.route("/dataset/dataset_info.json")
def serve_dataset_info():
    return send_from_directory(DATASET_DIR, "dataset_info.json")


@app.route("/model-chart/<filename>")
@app.route("/models/<filename>")
def serve_model_file(filename: str):
    if filename not in ALLOWED_CHARTS and filename != "metrics.json":
        abort(404)
    return send_from_directory(MODELS_DIR, filename)


init_storage()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
