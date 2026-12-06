# BiteLens — Insect Bite Pattern Recognition and Classification System Using Machine Learning

BiteLens is a Python and XAMPP PHP web application that screens photos for human skin, estimates the closest supported bite pattern, and shows basic care guidance. The prediction API also provides image overlays and records scan history in SQLite.

> **Educational Disclaimer:** This project is intended strictly for educational and academic demonstration purposes. It is **not** a medical device and does **not** replace professional medical diagnosis.

---

## Features

- **Single-Screen Bite Scanner** (`index.html`, served by XAMPP or Flask): Capture a photo or upload a close-up to see the closest bite pattern, model confidence, and basic care steps. The scanner labels rule-based demo scores when the trained model is unavailable.
- **Prediction Backend**:
  - **Human-Skin vs. Non-Skin Gatekeeper (`ml/skin_gate.py`)** filters likely non-skin uploads. See [skin gate metrics](models/skin_gate_metrics.json) for held-out accuracy and rejection rates.
  - **Inference and History APIs**: Prediction responses include visualizations and a ranked probability distribution. SQLite stores model scan history for the history and CSV export endpoints.
- **Training datasets (`Datasets/`)**:
  - The supplied `bite_dataset` and `bite_dataset_fst` folders cover ant, bed bug, chigger, mosquito, and tick bites. Training groups duplicate images before choosing their split.
  - `ddi_dataset` supplies additional human-skin images for a separate research filter. The filter uses `dataset/non_skin/` for negative examples.
- **Domain-Aware Dual-Backbone ML Pipeline (`ml/`)**:
  - `ml/skin_gate.py`: Trains the Human-Skin vs. Non-Skin Gatekeeper combining `ConvNeXt-Tiny` embeddings, top-10 KNN human-skin cosine similarity, and 16 Fitzpatrick I–VI inclusive chromaticity/graphic-flatness features.
  - `ml/features.py`: Extracts 116 skin-tone-resilient features (erythema excess maps, blob/peak counts, spatial PCA linearity, radial annular ring profiles, dark hemorrhagic punctum contrast, pale central pustule contrast, color histograms, and Sobel texture gradients).
  - `ml/train.py` exports the ConvNeXt-Tiny and clinical-feature classifier as `models/model.joblib`. See [classifier metrics](models/metrics.json) for held-out results. `ml/finetune.py` and `ml/calibrate.py` support optional EfficientNet fine-tuning and fusion.

---

## Quick Start

### 1. Activate Virtual Environment (or Install Dependencies)
```powershell
.\.venv\Scripts\Activate.ps1
# Or install fresh:
pip install -r requirements.txt
```

The trained scanner uses `models/model.joblib` and `models/skin_gate.joblib`. These files are excluded from Git. For a fresh checkout, restore trusted copies of both artifacts to `models/` or train them locally. ConvNeXt-Tiny weights are cached under `models/torch_cache/` and are downloaded on first use if the cache is empty.

### 2. Run the Web Application
- **Via XAMPP PHP (Recommended — Zero Extra Terminal Required):**
  1. Start **Apache** in the XAMPP Control Panel.
  2. Double-click `start_app.bat` or open **http://localhost/IPT_ABANCIO/**. XAMPP serves the scanner through `index.php` and runs model predictions through `api.php` and `ml/cli_bridge.py`.

  Use `start_app.bat` for the live camera preview. It also starts the Python service on `127.0.0.1:5000`. The preview samples the square viewfinder and shows an estimated area of visible skin change with the model’s bite-pattern confidence. Camera frames enter scan history when you select **Capture and scan**.
- **Or via Standalone Python Flask:** Run:
  ```powershell
  .\.venv\Scripts\python.exe app.py
  ```
  Then open **http://127.0.0.1:5000**.

---

## Dataset & Retraining Workflow

Retraining requires a local copy of the image datasets. The repository includes the dataset metadata and evaluation reports.

### Retrain the Bite Classifier from `Datasets`
```powershell
.\.venv\Scripts\python.exe -u ml\train.py
```

The bite folders use `train`, `validation`, and `test`. If an image appears in multiple splits, the test split takes priority over validation, and validation takes priority over training. Pass `--dataset-dir dataset` to train from the older prepared dataset.

### Train the DDI Research Skin Filter
```powershell
.\.venv\Scripts\python.exe -u ml\skin_gate.py
```

This saves the research filter under `BiteLens-training/ddi-skin-filter` in your home directory. Pass `--non-skin-dir` for a different negative-image source or `--models-dir` for a different research output directory.

To rebuild the skin gate used by the scanner from the older prepared `dataset/` layout, run this command with skin and non-skin images in each `train`, `val`, and `test` split.

```powershell
.\.venv\Scripts\python.exe -u ml\skin_gate.py --dataset-dir dataset --models-dir models
```
