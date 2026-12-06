# BiteLens Insect Bite Image Dataset (Real Kaggle Dataset Ready for Training)

This directory holds the older prepared dataset and the non-skin negatives. The default bite training source is the separate `Datasets` folder. The table below describes the original Kaggle Bug Bite Images import. See [dataset metadata](dataset_info.json) for the prepared dataset sources and split counts.

- **Source:** [Kaggle — moonfallidk/bug-bite-images](https://www.kaggle.com/datasets/moonfallidk/bug-bite-images)
- **Total Unique Valid Photos:** **1,272 RGB JPEG images** across **8 classes** (56 exact MD5 duplicates removed to prevent train/test leakage)
- **Splits:**
  - `dataset/train/` — **860 images** (85% stratified from Kaggle `training/`)
  - `dataset/val/` — **153 images** (15% stratified from Kaggle `training/`)
  - `dataset/test/` — **259 images** (official Kaggle `testing/` + `skin_of_color_testing/`, zero overlap with train/val)
  - `dataset/raw/` — Normalized full set organized by class

## Class Mapping

| Class Folder | Original Kaggle Folder | Display Name | Train | Val | Test | Total |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `mosquito_bite` | `mosquitos` | Mosquito Bite | 93 | 16 | 21 | 130 |
| `flea_bite` | `fleas` | Flea Bite | 111 | 20 | 25 | 156 |
| `bed_bug_bite` | `bed_bugs` | Bed Bug Bite | 123 | 22 | 51 | 196 |
| `tick_bite` | `ticks` | Tick Bite | 118 | 21 | 35 | 174 |
| `ant_bite` | `ants` | Ant Bite | 96 | 17 | 28 | 141 |
| `chigger_bite` | `chiggers` | Chigger Bite | 107 | 19 | 37 | 163 |
| `spider_bite` | `spiders` | Spider Bite | 105 | 19 | 27 | 151 |
| `healthy_skin` | `no_bites` | No Bite / Clear Skin | 107 | 19 | 35 | 161 |

## Commands

```powershell
# Audit dataset integrity
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --validate-only

# Train the Hybrid ConvNeXt-Tiny + Clinical Vision Ensemble
.\.venv\Scripts\python.exe ml\train.py --dataset-dir dataset
```

> **Educational Notice:** This dataset and trained model are intended solely for educational demonstration of machine learning pattern recognition and are not validated for clinical diagnosis.
