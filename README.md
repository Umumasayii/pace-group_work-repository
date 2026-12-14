<div align="center">

# 🌫️ Air Quality Risk Predictor

**Predict whether tomorrow will be a high-risk air-quality day from today's weather and pollution readings.**

[![CI](https://github.com/Umumasayii/pace-group_work-repository/actions/workflows/ci.yml/badge.svg)](https://github.com/Umumasayii/pace-group_work-repository/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![PyCaret 3.3.2](https://img.shields.io/badge/PyCaret-3.3.2-orange.svg)
![Streamlit](https://img.shields.io/badge/app-Streamlit-FF4B4B.svg)

*PACE AI Training · Group project*

</div>

---

## Table of contents

- [Overview](#overview)
- [Results](#results)
- [Quick start](#quick-start)
- [Using the app](#using-the-app)
- [How it works](#how-it-works)
- [Deployment](#deployment)
- [Project structure](#project-structure)
- [Development](#development)
- [Limitations and next steps](#limitations-and-next-steps)
- [Contributing](#contributing)

## Overview

Poor air quality is a health risk, especially for children, older people and anyone with
asthma or heart conditions. A day's warning gives people time to limit outdoor activity.

This project trains a classifier on daily satellite and weather data for the three districts of
**Kigali, Rwanda**. Given **today's** conditions,
it predicts the probability that **tomorrow** will be a high-risk air-quality day.

| | |
|---|---|
| **Task** | Binary classification: `high_risk_next_day` (0 / 1) |
| **Inputs** | PM2.5 (µg/m³), temperature (°C), humidity (%), wind speed (km/h), district, month |
| **Data** | 9,645 daily records, 2018-01-01 – 2026-10-31, districts Gasabo / Kicukiro / Nyarugenge (Google Earth Engine: NASA MERRA-2 PM2.5, ERA5-Land weather) |
| **Model** | Logistic Regression, best walk-forward CV AUC of 15 models compared with PyCaret |
| **Interface** | Streamlit web app with single and batch (CSV) prediction |

## Results

| Metric | Score | What it means |
|--------|------:|---------------|
Trained on **2018–2024**, tested on **2025–2026** (later days the model never saw).

| Metric | Score | What it means |
|--------|------:|---------------|
| ROC AUC (walk-forward CV, 2018–2024) | **0.927 ± 0.008** | Ranks risky days above safe days 93 % of the time |
| ROC AUC (test, 2025–2026) | **0.926** | Same on the later, unseen years |
| Accuracy (test) | 85.2 % | About 6 in 7 days classified correctly |
| Recall (test) | 79.0 % | Catches about 4 in 5 truly high-risk days |
| F1 (test) | 0.806 | Balance of precision and recall |

A day is high-risk when the **next** day's PM2.5 is at least **15 µg/m³** (WHO 24-hour guideline);
**41.5 %** of days are high-risk. The strongest signal is today's PM2.5: it averages **25.0 µg/m³**
before high-risk days and **10.4 µg/m³** before normal days.

Full metrics: [`src/models/model_metrics.json`](src/models/model_metrics.json).

## Quick start

**Prerequisite:** Python **3.11**. PyCaret 3.3.2 does not support Python 3.12 or later.

```bash
git clone https://github.com/Umumasayii/pace-group_work-repository.git
cd pace-group_work-repository

python3.11 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # also installs the project package from src/

streamlit run src/air_quality/app.py   # opens http://localhost:8501
```

The trained model is already in the repository, so you can run the app without retraining.

<details>
<summary><b>Run with Docker instead</b></summary>

```bash
docker build -t air-quality-app .
docker run -p 8501:8501 air-quality-app
```

Then open <http://localhost:8501>.
</details>

## Using the app

AirSense AI is a single page built around one action:

1. Enter today's **PM2.5**, **temperature**, **humidity** and **wind speed**, and choose the **district** and **month**.
2. Select **Predict Air Quality**. The result card shows the model's probability that tomorrow is a
   high-risk air-quality day, the class (**HIGH RISK** / **LOW RISK**, at the model's 50 % threshold),
   a short explanation and one precaution.

Everything else is under **Show More**, collapsed by default:

| Tab | What it shows |
|-----|---------------|
| Prediction insights | Exact Logistic Regression contribution of each input to this forecast |
| Scenario analysis | Change the inputs and compare the model's probability with your forecast |
| Model performance | Deployed-model metrics, plus chronological hold-out, walk-forward CV and LOOCV for the baseline vs. a feature-engineered model |
| Model comparison | PyCaret `compare_models()` leaderboard of 15 models (CV and hold-out scores), with Logistic Regression as the winner |
| Batch prediction | Upload a CSV, preview the predictions and download them |
| About the model | Architecture, data, features, validation, limitations and intended use |

Batch CSV columns (`month` can be given instead of `day`):

```csv
day,pm25_today,temperature_c,humidity_pct,wind_kmh,region
2026-07-11,14.5,20.4,71.0,1.7,Gasabo
2026-08-02,32.0,21.3,60.0,0.9,Nyarugenge
```

Uploaded files go through the same cleaning as the training data, and missing values are filled automatically.

## How it works

```mermaid
flowchart LR
    A[Kigali CSV<br/>9,645 rows] --> B[Cleaning<br/>preprocessing.py]
    B --> C[PyCaret pipeline<br/>impute → one-hot → scale]
    C --> D[Logistic Regression]
    D --> E[(model .pkl)]
    E --> F[Streamlit app]
```

**1. Data cleaning** ([`src/air_quality/preprocessing.py`](src/air_quality/preprocessing.py)).
The same code is used for training and in the app, so both always clean data the same way.

The Kigali dataset has no missing values or duplicates. The cleaning rules still guard the app and
batch uploads: duplicates are dropped, district labels are tidied, impossible values (PM2.5 ≥ 600,
humidity outside 0–100 %) become missing and are filled with the training median, and `month` is
taken from the date (`YYYY-MM-DD`, or `M/D/YYYY` as spreadsheets save it).

**Split** ([`src/air_quality/data.py`](src/air_quality/data.py)). Chronological, never random:
train on 2018-01-01 – 2024-12-30, test on 2025-01-01 – 2026-10-31. 2024-12-31 is dropped because its
label is the first test day's PM2.5. Cross-validation is walk-forward (5 folds, each trained on
earlier days only).

**2. Model selection** ([`src/air_quality/compare.py`](src/air_quality/compare.py)).
PyCaret compared 15 classifiers with walk-forward cross-validation and ranked them by **AUC**, which
doesn't depend on the decision threshold. Top five:

| Model | CV AUC (2018–2024) | Test AUC (2025–2026) |
|-------|-------:|-------:|
| **Logistic Regression** ✔ | **0.927** | **0.926** |
| Gradient Boosting | 0.919 | 0.926 |
| MLP | 0.916 | 0.923 |
| Ridge Classifier | 0.916 | 0.921 |
| AdaBoost | 0.916 | 0.923 |

Logistic Regression has the best CV AUC, outputs probabilities (which the app shows) and is easy to
interpret. More complex models did not do better.

**3. Training** ([`src/air_quality/train.py`](src/air_quality/train.py)).
The model is scored with walk-forward CV on 2018–2024 and on the 2025–2026 test years. It is then
refit on all 9,645 rows and saved to `src/models/`.

## Deployment

The trained model is committed with the code, so deploying needs no training, database or secrets.
Choose one of three options:

| Option | Best for | How |
|--------|----------|-----|
| **Streamlit Community Cloud** | Free public demo link | On [share.streamlit.io](https://share.streamlit.io): **Create app** → this repo, branch `main`, main file `src/air_quality/app.py` → *Advanced settings*: Python **3.11** → **Deploy** |
| **Docker on a server** | Full control, internal use | `docker build -t air-quality-app .` then `docker run -d --restart unless-stopped -p 80:8501 air-quality-app` |
| **Managed containers** (Cloud Run, App Runner, Render…) | Production, HTTPS, auto-scaling | Deploy the `Dockerfile`, container port `8501`, health check `/_stcore/health`, ≥ 1 GB memory |

Step-by-step instructions, updating the model in production and troubleshooting:
**[docs/deployment.md](docs/deployment.md)**.

## Project structure

```
pace-group_work-repository/
├── .github/workflows/ci.yml     # Runs the test suite on every push and pull request
├── .streamlit/config.toml       # Streamlit server and theme settings
├── docs/
│   ├── app.md                   # Detailed app and model notes
│   └── deployment.md            # Deployment guide
├── src/
│   ├── air_quality/             # Python package: all project code
│   │   ├── config.py            # File paths (data, models), one place
│   │   ├── preprocessing.py     # Cleaning rules shared by training and app
│   │   ├── train.py             # Train and export the deployed model
│   │   ├── evaluate.py          # Chronological / walk-forward / LOOCV evaluation -> models/evaluation.json
│   │   ├── compare.py           # 15-model compare_models() leaderboard -> models/model_comparison.json
│   │   ├── app.py               # Streamlit app: page orchestration and widgets
│   │   ├── services/
│   │   │   └── prediction.py    # Model loading, validation, inference, explanations
│   │   └── ui/
│   │       ├── render.py        # Fills the HTML templates, icon set
│   │       ├── templates/       # header, hero, result, metric, footer ... (.html)
│   │       └── static/          # css/styles.css (design tokens), assets/logo.svg
│   ├── data/
│   │   ├── raw/                 # Original data (read-only)
│   │   ├── processed/           # Generated by the notebook (git-ignored)
│   │   └── README.md            # Data dictionary
│   ├── models/                  # Trained model (.pkl), metrics and evaluation (.json)
│   ├── notebooks/               # Exploratory analysis and model comparison
│   └── tests/                   # pytest test suite
├── Dockerfile                   # Container image for the app
├── packages.txt                 # System packages for Streamlit Community Cloud
├── pyproject.toml               # Package metadata and pytest settings
├── requirements.txt             # Runtime dependencies (pinned)
└── requirements-dev.txt         # Plus Jupyter and pytest
```

See [`src/data/README.md`](src/data/README.md) for the full data dictionary.

## Development

```bash
pip install -r requirements-dev.txt    # adds Jupyter and pytest
```

| Task | Command |
|------|---------|
| Run the tests | `pytest` |
| Retrain the model | `python -m air_quality.train` |
| Open the analysis notebook | `jupyter lab src/notebooks/air_quality_pycaret.ipynb` |
| Regenerate the notebook from source | `python src/notebooks/build_notebook.py` ⚠️ overwrites the notebook and its outputs |

The test suite covers the cleaning rules, the saved model and a start-up test of the Streamlit app.
GitHub Actions runs it on every pull request.

To read data and models from a different folder, for example in a deployment, set the
`AIR_QUALITY_HOME` environment variable to a folder containing `data/` and `models/`.

## Limitations and next steps

- **Coarse satellite data.** MERRA-2 PM2.5 pixels are ~55–69 km wide and ERA5-Land ~11 km, so the
  three districts have very similar values; these are reanalysis estimates, not ground stations.
- **Recall of 79 %.** About one in five high-risk days is missed at the default threshold.
- **Only today's readings.** Features such as yesterday's PM2.5 or the 3-day trend (computed per
  district, allowing for the September 2025 gaps) would likely improve the forecast.

## Contributing

1. Create a branch from `main`: `git checkout -b feature/<short-description>`
2. Put Python code in `src/air_quality/`, and add new file paths to `config.py` instead of
   hard-coding them.
3. Change cleaning rules **only** in `preprocessing.py`, then retrain the model. The notebook keeps
   its own copy of the cleaning steps for explanation; update it too.
4. Run `pytest` before pushing.
5. Open a pull request to `main`. CI must pass before merging.
