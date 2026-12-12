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

This project trains a classifier on daily readings from three regions. Given **today's** conditions,
it predicts the probability that **tomorrow** will be a high-risk air-quality day.

| | |
|---|---|
| **Task** | Binary classification: `high_risk_next_day` (0 / 1) |
| **Inputs** | PM2.5 (µg/m³), temperature (°C), humidity (%), wind speed (km/h), region, month |
| **Data** | 969 daily records, 1 Jan – 15 Nov 2025, regions North / South / East |
| **Model** | Logistic Regression, one of three linear models tied for the best AUC in PyCaret's comparison |
| **Interface** | Streamlit web app with single and batch (CSV) prediction |

## Results

| Metric | Score | What it means |
|--------|------:|---------------|
| ROC AUC (5-fold CV) | **0.885 ± 0.038** | Ranks risky days above safe days 88 % of the time |
| ROC AUC (hold-out) | **0.888** | Same on 20 % of data never used in training |
| Accuracy (hold-out) | 83.3 % | About 5 in 6 days classified correctly |
| Recall (hold-out) | 67.7 % | Catches about 2 in 3 truly high-risk days |
| F1 (hold-out) | 0.724 | Balance of precision and recall |

About **32 %** of days in the data are high-risk. The strongest signal is today's PM2.5:
it averages **78 µg/m³** before high-risk days and **54 µg/m³** before normal days.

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

1. Enter today's **PM2.5**, **temperature**, **humidity** and **wind speed**, and choose the **region** and **month**.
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
2025-07-11,103.4,19.9,45.4,11.2,South
2025-03-28,42.4,32.0,37.8,10.9,North
```

Uploaded files go through the same cleaning as the training data, and missing values are filled automatically.

## How it works

```mermaid
flowchart LR
    A[Raw CSV<br/>969 rows] --> B[Cleaning<br/>preprocessing.py]
    B --> C[PyCaret pipeline<br/>impute → one-hot → scale]
    C --> D[Logistic Regression]
    D --> E[(model .pkl)]
    E --> F[Streamlit app]
```

**1. Data cleaning** ([`src/air_quality/preprocessing.py`](src/air_quality/preprocessing.py)).
The same code is used for training and in the app, so both always clean data the same way.

| Issue found | Rows | Fix |
|-------------|-----:|-----|
| Exact duplicate rows | 12 | Dropped |
| Inconsistent region labels (`' north '`, `'south'`) | 16 | Trimmed and title-cased |
| PM2.5 = 600 (placeholder code, ~5× the real maximum) | 4 | Treated as missing |
| Humidity = 145 % (physically impossible) | 4 | Treated as missing |
| Missing PM2.5 / humidity / wind readings | 8 / 11 / 20 | Median imputation inside the pipeline |
| Date stored as text | – | Parsed; `month` extracted as a feature |

**2. Model selection** ([`src/notebooks/air_quality_pycaret.ipynb`](src/notebooks/air_quality_pycaret.ipynb)).
PyCaret compared a range of classifiers with stratified 10-fold cross-validation and ranked them by
**AUC**. AUC doesn't depend on the decision threshold, which matters because the classes are imbalanced.
Three linear models came out on top, effectively tied, ahead of the tree-based ensembles:

| Model | CV AUC |
|-------|-------:|
| Ridge Classifier | 0.8867 |
| Linear Discriminant Analysis | 0.8867 |
| **Logistic Regression** ✔ | 0.8866 |
| Gradient Boosting | 0.8628 |
| Random Forest | 0.8603 |

Logistic Regression was chosen because it outputs probabilities (Ridge does not), which the app's
adjustable threshold relies on, and because it's easy to interpret.

**3. Training** ([`src/air_quality/train.py`](src/air_quality/train.py)).
The model is scored with 5-fold CV on 80 % of the data and on a 20 % hold-out set. It is then refit
on all 957 cleaned rows and saved to `src/models/`.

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

- **Random train/test split on time-ordered data.** Days are shuffled before splitting, so the model
  is partly evaluated on days that come *before* days it trained on. A time-based split
  (train on earlier months, test on later ones) would give a more honest estimate.
- **Recall of 68 %.** About one in three high-risk days is missed at the default threshold.
- **Only today's readings.** Features such as yesterday's PM2.5 or the 3-day trend would likely
  improve the forecast.
- **Small demo dataset.** 957 cleaned rows from three regions over less than a year.

## Contributing

1. Create a branch from `main`: `git checkout -b feature/<short-description>`
2. Put Python code in `src/air_quality/`, and add new file paths to `config.py` instead of
   hard-coding them.
3. Change cleaning rules **only** in `preprocessing.py`, then retrain the model. The notebook keeps
   its own copy of the cleaning steps for explanation; update it too.
4. Run `pytest` before pushing.
5. Open a pull request to `main`. CI must pass before merging.
