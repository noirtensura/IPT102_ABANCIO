# BiteLens — Insect Bite Pattern Recognition and Classification System Using Machine Learning

A complete Python + XAMPP PHP Machine Learning web application, interactive landing page, and multi-source real image dataset that verifies whether an uploaded image depicts human skin, extracts deep semantic and dermatological color/morphology features, estimates calibrated probabilities across 8 skin-pattern categories, visualizes image processing overlays, logs prediction history in SQLite, and presents structured educational guidance.

> **Educational Disclaimer:** This project is intended strictly for educational and academic demonstration purposes. It is **not** a medical device and does **not** replace professional medical diagnosis.

---

## Features

- **Editorial Landing Page & Interactive ML Workspace** (`index.php`, `templates/index.html`, `static/css/styles.css`, `static/js/app.js`):
  - **Interactive Drag-and-Zoom Bite Cropper**: Center and zoom tightly onto the bite before classification, plus an optional **3-Question Context Matcher** (body location, sensation, exposure) for transparent Bayesian refinement.
  - **Human-Skin vs. Non-Skin Gatekeeper (`ml/skin_gate.py`)**: Trained binary ensemble + out-of-distribution KNN guard (`models/skin_gate.joblib`, **99.46% test accuracy**, **100% unseen non-skin rejection**, **99.62% TTA human-skin recall** across Fitzpatrick skin tones I–VI). Automatically classifies non-skin uploads (objects, animals, documents, screenshots, charts, scenery) as **No Bite (Not Human Skin)**.
  - **Image Processing Visualizations**: Switch live between **Original**, **Erythema Redness Heatmap**, and **Pattern Geometry Overlay** (detected lesion peaks, PCA linear alignment axis, and concentric ring markers).
  - **Calibrated Probability Distribution**: Ranked horizontal probability bars + inline SVG donut visualization.
  - **Educational Pattern Guidance**: Visual signature, spatial arrangement, common skin areas, typical timeline, general comfort tips, and when to seek healthcare advice.
  - **SQLite Prediction History Dashboard**: Persisted classification log with category filter, search, detail modal, delete/clear controls, and one-click CSV export.
- **Ready-to-Train Image Dataset (`dataset/`)**:
  - Populated with **1,445 deduplicated real photos** across **8 categories** (`mosquito_bite`, `flea_bite`, `bed_bug_bite`, `tick_bite`, `ant_bite`, `chigger_bite`, `spider_bite`, `healthy_skin`) spanning Fitzpatrick skin tones I–VI (`train=1,007`, `val=177`, `test=261`), plus **780 non-skin negatives** in `dataset/non_skin/` (`train=562`, `val=109`, `test=109`) for training the skin gatekeeper.
  - Standard `ImageFolder` directory layout (`train/`, `val/`, `test/`) compatible with `ml/train.py`, `ml/finetune.py`, `ml/skin_gate.py`, PyTorch, TensorFlow/Keras, and YOLOv8-cls.
- **Domain-Aware Dual-Backbone ML Pipeline (`ml/`)**:
  - `ml/skin_gate.py`: Trains the Human-Skin vs. Non-Skin Gatekeeper combining `ConvNeXt-Tiny` embeddings, top-10 KNN human-skin cosine similarity, and 16 Fitzpatrick I–VI inclusive chromaticity/graphic-flatness features.
  - `ml/features.py`: Extracts 116 skin-tone-resilient features (erythema excess maps, blob/peak counts, spatial PCA linearity, radial annular ring profiles, dark hemorrhagic punctum contrast, pale central pustule contrast, color histograms, and Sobel texture gradients).
  - `ml/train.py` & `ml/finetune.py` & `ml/calibrate.py`: Trains and calibrates the Dual-Backbone Ensemble (**End-to-End Fine-Tuned EfficientNet-B0** + **ConvNeXt-Tiny 768-d & Clinical Soft-Voting Ensemble**), exporting `models/model.joblib`, `models/efficientnet_b0_ft.pt`, `models/skin_gate.joblib`, `models/metrics.json`, and diagnostic plots (`confusion_matrix.png`, `class_performance.png`, `feature_importance.png`).

---

## Quick Start

### 1. Activate Virtual Environment (or Install Dependencies)
```powershell
.\.venv\Scripts\Activate.ps1
# Or install fresh:
pip install -r requirements.txt
```

### 2. Run the Web Application
- **Via XAMPP PHP (Recommended — Zero Extra Terminal Required):**
  1. Start **Apache** in the XAMPP Control Panel.
  2. Open **http://localhost/IPT_102/** (serves `index.php` automatically and bridges live predictions, SQLite history, CSV export, and retraining through `api.php` → `ml/cli_bridge.py`).
- **Or via Standalone Python Flask:** Double-click `start_app.bat` or run:
  ```powershell
  .\.venv\Scripts\python.exe app.py
  ```
  Then open **http://127.0.0.1:5000**.

---

## Dataset & Retraining Workflow

### Validate the Ready-to-Train Dataset
```powershell
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --validate-only
```

### Retrain the 8-Class Dual-Backbone Bite Classifier
```powershell
.\.venv\Scripts\python.exe -u ml\train.py
.\.venv\Scripts\python.exe -u ml\finetune.py
```

### Retrain the Human-Skin vs. Non-Skin Gatekeeper ("Not Human Skin -> No Bite")
```powershell
.\.venv\Scripts\python.exe -u ml\skin_gate.py
```
