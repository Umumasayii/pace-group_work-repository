# Air Quality High-Risk Day Predictor — Project Documentation

PACE AI Training · Group work repository
Last updated: 2026-12-12

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Dataset](#3-dataset)
4. [Data quality issues and cleaning](#4-data-quality-issues-and-cleaning)
5. [Exploratory findings](#5-exploratory-findings)
6. [Feature engineering](#6-feature-engineering)
7. [Modelling — Phase 1: PyCaret exploration](#7-modelling--phase-1-pycaret-exploration)
8. [Modelling — Phase 2: scikit-learn with temporal validation](#8-modelling--phase-2-scikit-learn-with-temporal-validation)
9. [Decision threshold](#9-decision-threshold)
10. [Results](#10-results)
11. [AirSense AI web app](#11-airsense-ai-web-app)
12. [How to reproduce](#12-how-to-reproduce)
13. [Limitations and next steps](#13-limitations-and-next-steps)
14. [Change log](#14-change-log)

---

## 1. Project overview

**Goal:** predict whether **tomorrow** will be a *high-risk* air-quality day, using today's
measurements.

| Item | Value |
|------|-------|
| Problem type | Binary **classification** (target is 0/1, not a continuous value) |
| Target (y) | `high_risk_next_day` — 1 if the next day is high-risk |
| Predictors (X) | `pm25_today`, `temperature_c`, `humidity_pct`, `wind_kmh`, `region`, `month` (derived from `day`) |
| Final model | Logistic Regression (scikit-learn pipeline) |
| Delivery | Streamlit web app (single and batch CSV predictions) |

Work was done in two phases:

1. **Exploration (notebook).** Clean the data and compare many algorithms with PyCaret.
   Logistic Regression was chosen.
2. **Production training script.** Rebuild the chosen model in plain scikit-learn with
   **time-aware validation**, compare a baseline against an engineered-feature version,
   tune the decision threshold, and export the model for the app.

---

## 2. Repository structure

```
pace-group_work-repository/
├── PROJECT_DOCUMENTATION.md        ← this file
├── README.md
├── .streamlit/config.toml          AirSense AI theme (colours, font)
├── Data/
│   └── air_quality_demo.csv        raw dataset (969 rows)
├── Scripts/
│   ├── air_quality_pycaret.ipynb   Phase 1: inspection, cleaning, PyCaret model comparison
│   └── build_air_quality_nb.py     script that generates the notebook
└── App/
    ├── train_model.py              Phase 2: trains, validates and exports the model
    ├── app.py                      AirSense AI Streamlit app (7 pages)
    ├── style.css                   AirSense AI visual design
    ├── air_quality_high_risk_model.pkl   exported sklearn Pipeline
    ├── model_metrics.json          metrics + tuned threshold (read by the app)
    ├── holdout_predictions.csv     per-row predictions on the hold-out period
    ├── requirements.txt            pinned dependencies
    └── README_local.md             short app guide
```

---

## 3. Dataset

File: `Data/air_quality_demo.csv`. It has **969 raw rows** covering **2025-01-01 → 2025-11-15**
(319 distinct dates), with several regions recorded per day.

| Column | Type | Description |
|--------|------|-------------|
| `day` | date (text in CSV) | Date of the measurements |
| `pm25_today` | float | Fine particulate matter PM2.5 today (µg/m³) |
| `temperature_c` | float | Air temperature (°C) |
| `humidity_pct` | float | Relative humidity (%) |
| `wind_kmh` | float | Wind speed (km/h) |
| `region` | text | `East`, `North`, `South` |
| `high_risk_next_day` | 0/1 | **Target**: whether the following day is high-risk |

Class balance: about **32 % positive** (high-risk), so the classes are moderately imbalanced.

---

## 4. Data quality issues and cleaning

Inspection in the notebook found these issues:

| # | Issue | Rows affected | Fix |
|---|-------|---------------|-----|
| 1 | Exact duplicate rows | 12 | Dropped |
| 2 | Inconsistent `region` labels (`' north '`, `'south'`) | 16 | `strip()` + Title-case |
| 3 | `pm25_today = 600`: a repeated placeholder, about 5× the real max of 121.4; all labelled *not* high-risk | 4 | Set to missing (NaN) |
| 4 | `humidity_pct = 145`: impossible (> 100 %) | 4 | Set to missing |
| 5 | Missing `pm25_today` / `humidity_pct` / `wind_kmh` | 8 / 11 / 20 | **Median imputation inside the model pipeline** (fit on training data only) |
| 6 | `day` stored as text | all | Parsed to datetime; `month` derived |

Phase 2 added some defensive rules. They don't change this dataset, but they protect against bad
future files:

- Negative PM2.5 and negative wind speed are set to missing.
- Rows with an unparseable date or an invalid target (anything other than 0/1) are dropped.
- Numeric columns are coerced with `errors='coerce'`, so stray text becomes missing instead of crashing.

**After cleaning:** 957 rows (South 323, North 320, East 314). Missing values still to impute:
`pm25_today` 12, `humidity_pct` 15, `wind_kmh` 20.

> Note: 9 `day + region` pairs appear twice with different readings. They were **kept**
> because they could come from different stations.

The same cleaning rules are applied in `train_model.py` (`load_data`) and in the app
(`prepare`), so batch-uploaded files are treated the same way as the training data.

---

## 5. Exploratory findings

Mean of each predictor by target class (cleaned data):

| Target | PM2.5 | Temperature | Humidity | Wind |
|--------|------:|------------:|---------:|-----:|
| 0 (not high-risk) | 54.0 | 24.7 | 52.8 | 10.0 |
| 1 (high-risk) | **78.2** | 25.1 | 57.1 | 9.8 |

High-risk rate by region: **South 53 %**, North 30 %, East 13 %.

High-risk rate by month varies from 14 % (June) to 43 % (March) and does not rise or fall
steadily through the year.

**Takeaways:** today's PM2.5 is by far the strongest signal, region matters a lot, and
humidity has a small effect. Wind and temperature barely differ between the two classes.

---

## 6. Feature engineering

### 6.1 Features derived from raw columns

| Derived feature | From | Reason |
|-----------------|------|--------|
| `month` | `day` | Captures seasonality. Day-of-month and weekday were **not** used because they have no physical meaning for air quality here. |
| `region` (cleaned) | `region` | Whitespace/case fixed so the same region is not split into several categories. |
| Missing-value flags (implicit) | sentinel values | `600` PM2.5 and `145 %` humidity were turned into NaN so the model never learns from fake numbers. |

The raw `day` column is **not** a model input. It is used only to order rows in time for the
train/test split.

### 6.2 Preprocessing pipeline (per feature group)

All preprocessing lives **inside** a scikit-learn `Pipeline` / `ColumnTransformer`. It is
therefore fit only on the training rows of each fold, which prevents data leakage, and it is
saved together with the model in the `.pkl`.

| Feature group | Columns | Baseline pipeline | Engineered pipeline |
|---------------|---------|-------------------|---------------------|
| Weather | `pm25_today`, `temperature_c`, `humidity_pct`, `wind_kmh` | Median impute → StandardScaler | Median impute → StandardScaler → **PolynomialFeatures(degree 2)** → StandardScaler |
| Region | `region` | Most-frequent impute → One-hot (`handle_unknown='ignore'`) | same |
| Season | `month` | Median impute → StandardScaler (treated as a number) | Most-frequent impute → **periodic cubic SplineTransformer** |
| **Total model inputs** | | **8** | **20** |

### 6.3 Engineered candidate in detail

1. **Polynomial interactions (degree 2).** The 4 weather variables are expanded into
   4 linear terms + 4 squares + 6 pairwise interactions (14 columns). Examples:
   `pm25_today²` and `pm25_today × humidity_pct`. This lets a *linear* model capture
   curved effects, and effects that change with other conditions (for example, high PM2.5
   combined with low wind).
2. **Periodic seasonal splines for `month`.** As a plain number, December (12) and
   January (1) look far apart. A periodic spline with fixed knots at 1, 4, 7, 10 and 13
   wraps around the calendar, so December sits next to January. The 3 smooth basis
   columns can also represent seasons that peak mid-year. Because the knots are fixed
   rather than learned, months that are missing from early training folds can still be
   transformed.
3. **Re-scaling after expansion.** Squares and products have very different scales, so
   they are standardised again before regularised Logistic Regression.

### 6.4 Did the engineered features help?

**No.** On the time-ordered validation folds:

| Candidate | CV average precision | CV ROC-AUC (mean ± std) | Best `C` | Best `class_weight` |
|-----------|---------------------:|------------------------:|---------:|--------------------|
| **Baseline** ✅ | **0.787** | **0.862 ± 0.010** | 1.0 | balanced |
| Engineered | 0.760 | 0.844 ± 0.022 | 0.1 | None |

The simpler baseline won and is the exported model. With about 760 training rows, the extra
12 columns added variance (the scores also varied more between folds) without adding
signal. This matches the EDA, which showed an almost linear PM2.5 effect plus a region
offset. The engineered pipeline is kept in the code so the comparison can be repeated
when more data arrives.

---

## 7. Modelling — Phase 1: PyCaret exploration

Notebook: `Scripts/air_quality_pycaret.ipynb`

- `setup()`: 80/20 **random** stratified split, median imputation, normalisation,
  one-hot `region`, stratified 5-fold CV, `session_id=42`.
- `compare_models(sort="AUC")` ranked all classifiers by **AUC**, because AUC does not
  depend on a threshold and suits imbalanced classes.
- Ridge and linear SVM rank highly but give **no probabilities**, so **Logistic Regression**
  was chosen as the best model that outputs a probability.

Phase 1 results (random split):

| Metric | Value |
|--------|------:|
| 5-fold CV AUC | 0.885 ± 0.038 |
| Hold-out AUC | 0.888 |
| Hold-out accuracy | 83.3 % |
| Hold-out recall | 67.7 % |
| Hold-out F1 | 0.724 |

### Why we moved on from Phase 1

| Problem with Phase 1 | Consequence | Phase 2 fix |
|----------------------|-------------|-------------|
| Random split ignores time order | The model trains on "future" days and tests on "past" ones, so scores are optimistic for real forecasting | Chronological split + time-ordered CV |
| The label is about *tomorrow* | Day *t*'s label describes day *t+1*, which can sit in the test set, so information leaks | One-day gap between train and validation/test |
| Fixed 0.5 threshold | Recall was only 68 %, so about 1 in 3 high-risk days was missed | Threshold tuned for ≥ 80 % recall |
| Default hyper-parameters | `C` and `class_weight` were never tuned | Grid search over both |
| Heavy dependency (PyCaret, Python 3.11 only) | Harder to deploy | Plain scikit-learn pipeline |

---

## 8. Modelling — Phase 2: scikit-learn with temporal validation

Script: `App/train_model.py`

### 8.1 Chronological train / test split

- Distinct dates are sorted. The first ~80 % become **training** data and the last ~20 % become
  the **hold-out test**.
- Cutoff: **2025-09-13**.
  - Train: 2025-01-01 → 2025-09-11 (**762 rows**, 31.5 % positive)
  - Gap: 2025-09-12 (**3 rows** dropped, because their label describes the first test day)
  - Test: 2025-09-13 → 2025-11-15 (**192 rows**, 35.4 % positive)
- The test period is used **once**, at the very end. It plays no part in model choice,
  tuning or threshold choice.

### 8.2 Expanding-window cross-validation (training data only)

`TimeSeriesSplit` over **dates** (all rows of one date stay together), with the same one-day gap:

| Fold | Train dates up to | Validation dates | Train rows | Validation rows |
|-----:|-------------------|------------------|-----------:|----------------:|
| 1 | 2025-02-12 | 2025-02-14 → 03-27 | 129 | 126 |
| 2 | 2025-03-26 | 2025-03-28 → 05-08 | 255 | 126 |
| 3 | 2025-05-07 | 2025-05-09 → 06-19 | 381 | 126 |
| 4 | 2025-06-18 | 2025-06-20 → 07-31 | 507 | 126 |
| 5 | 2025-07-30 | 2025-08-01 → 09-11 | 633 | 126 |

Each fold must contain both classes, otherwise the script stops with an error.

### 8.3 Hyper-parameter search

`GridSearchCV` over these folds for **both** candidate pipelines:

- `C` ∈ {0.01, 0.1, 1, 10}: regularisation strength
- `class_weight` ∈ {None, `balanced`}: up-weighting of the minority class

Selection metric: **average precision** (area under the precision-recall curve). It focuses on
the positive (high-risk) class and is more informative than ROC-AUC when classes are
imbalanced. ROC-AUC is also recorded.

The winner is refit on all 762 training rows. Selected: **baseline, `C = 1.0`,
`class_weight = 'balanced'`**.

### 8.4 Supplementary validation views

| View | What it does | Caveat |
|------|--------------|--------|
| Walk-forward CV | Out-of-fold predictions from the 5 folds above | Main validation estimate; also used for the threshold |
| Walk-forward, one day at a time | Retrains before **every** date (after the first 40 %) and predicts only that date | Closest to real daily use |
| LOOCV | Leave-one-row-out | **Not** a forecasting estimate, because it trains on future rows. Shown for comparison only (`--skip-loocv` to skip) |

---

## 9. Decision threshold

A probability becomes a "High risk" flag when it is **≥ threshold**.

- Requirement used: **recall ≥ 80 %** (catch at least 4 in 5 high-risk days). This target is
  an illustrative design choice, **not** an official health standard.
- Among thresholds that meet the recall target on the walk-forward validation
  predictions, the one with the **highest precision** is chosen.
- Result: **threshold = 0.509**. It is saved in `model_metrics.json` and used as the app's default
  (shown as 0.50 because the slider moves in steps of 0.05).

---

## 10. Results

### 10.1 Final model on each evaluation view (threshold 0.509)

| View | Rows | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision | Brier |
|------|-----:|---------:|----------:|-------:|---:|--------:|---------------:|------:|
| Walk-forward CV | 630 | 0.746 | 0.593 | 0.804 | 0.683 | 0.853 | 0.773 | 0.173 |
| Walk-forward, one day at a time | 459 | 0.786 | 0.620 | 0.787 | 0.694 | 0.865 | 0.763 | 0.148 |
| LOOCV (not a forecast) | 762 | 0.795 | 0.644 | 0.783 | 0.707 | 0.874 | 0.785 | 0.145 |
| **Hold-out test (Sep–Nov)** | **192** | **0.802** | **0.656** | **0.926** | **0.768** | **0.908** | **0.820** | **0.149** |

Hold-out confusion matrix:

|  | Predicted not high-risk | Predicted high-risk |
|--|------------------------:|--------------------:|
| **Actually not high-risk** | 91 (TN) | 33 (FP) |
| **Actually high-risk** | 5 (FN) | 63 (TP) |

The model caught **63 of 68** high-risk days in the hold-out period, at the cost of
33 false alarms.

### 10.2 Phase 1 vs Phase 2

| | Phase 1 (PyCaret, random split, thr 0.5) | Phase 2 (sklearn, time split, thr 0.509) |
|--|--:|--:|
| Hold-out AUC | 0.888 | 0.908 |
| Hold-out accuracy | 83.3 % | 80.2 % |
| Hold-out recall | 67.7 % | **92.6 %** |
| Hold-out F1 | 0.724 | 0.768 |

> These two hold-out sets are **different**: a random 20 % in Phase 1, the last ~20 % of dates
> in Phase 2. The numbers are therefore indicative, not a strict comparison. The main gains in
> Phase 2 are the more **honest** validation and a much **higher recall**. Accuracy dropped
> slightly because the model now raises more alarms on purpose.

### 10.3 What the model learned

Coefficients of the exported Logistic Regression. Numeric inputs are standardised, so each
value is the change in log-odds per 1 standard deviation:

| Feature | Coefficient | Interpretation |
|---------|------------:|----------------|
| `pm25_today` | **+1.90** | Dominant driver: more PM2.5 today means much higher risk tomorrow |
| `month` | +0.51 | Later months somewhat riskier (linear trend; see limitations) |
| `temperature_c` | +0.51 | Warmer days slightly riskier |
| `region = East` | −0.45 | Lowest-risk region |
| `region = South` | +0.40 | Highest-risk region |
| `humidity_pct` | +0.25 | Small positive effect |
| `region = North` | +0.06 | Close to average |
| `wind_kmh` | +0.02 | Practically no effect in this data |

---

## 11. AirSense AI web app

Files: `App/app.py` (pages and logic), `App/style.css` (visual design), `.streamlit/config.toml`
(theme colours and font). The interface follows the group's **AirSense AI design prototype**
(`AirSense_AI_Design.html`): a navy sidebar, teal accents and white cards. Unlike the prototype,
every number, chart and explanation comes from the **trained model, `model_metrics.json` or the
dataset**. Nothing is simulated.

| Page | What it shows | Source |
|------|---------------|--------|
| **Overview** | Hero banner; latest PM2.5 and wind (15 Nov 2025); current forecast probability; model status; 30-day PM2.5 chart; tomorrow's outlook | Dataset + model |
| **Risk forecast** | Input form (region, PM2.5, temperature, humidity, wind, month) → probability gauge with threshold tick; threshold slider; batch CSV scoring with download | Model |
| **Explainable AI** | Per-feature contributions for the current forecast (diverging bars, log-odds) and the model's overall coefficients | Model coefficients |
| **Scenario lab** | What-if sliders → baseline vs alternative probability and change in percentage points | Model |
| **Historical trends** | Region and period filters; PM2.5 line chart with hover tooltip; ▲ markers on days followed by a high-risk day; data table; CSV download; summary tiles | Dataset |
| **Action center** | Alert-workflow status based on the current forecast vs threshold; audience-specific preparation guidance | Model + fixed guidance text |
| **Model performance** | Previous PyCaret results; hold-out KPIs; chronological split and fold diagram (to scale); validation summary; confusion matrix; feature-engineering steps; baseline vs engineered table | `model_metrics.json` |

Behaviour worth knowing:

- **Default inputs** are the latest observed day for South (15 Nov 2025), including its month.
  They are edited on the *Risk forecast* page and shared by every other page.
- **Decision threshold** defaults to the trained value (0.51). Changing it on the forecast page
  updates every page.
- **Explanations are exact.** For logistic regression, contribution = coefficient × (feature
  value − training mean) in the transformed space. The contributions add up exactly to the
  forecast's log-odds.
- **Months outside the training data** (December) trigger a warning on the forecast and
  explanation pages, because the month effect is extrapolated there.
- **Batch cleaning matches training:** region labels are tidied; PM2.5 ≥ 600 or < 0, humidity
  outside 0–100 % and negative wind become missing. Unknown regions get a warning.
- **Deep links:** `?page=overview|predict|explain|scenario|history|alerts|model` opens a page directly.
- The app is a decision-support demo, **not** an official air-quality warning service.

---

## 12. How to reproduce

From the repository root (Python 3.11 recommended):

```bash
pip install -r App/requirements.txt

# Re-train and re-export the model (~1 minute)
python App/train_model.py
python App/train_model.py --skip-loocv          # faster
python App/train_model.py --help                # all options (--data, --output, --jobs, ...)

# Run the app (from the repository root so the .streamlit theme is picked up)
streamlit run App/app.py
```

> ⚠️ The `.pkl` is a pickled scikit-learn object. Train and run the app with the **same
> scikit-learn version** (pinned to 1.4.2), otherwise the model may fail to load.

To rerun the Phase 1 exploration, open `Scripts/air_quality_pycaret.ipynb`. It needs
`pycaret==3.3.2` on Python 3.11.

---

## 13. Limitations and next steps

**Limitations**

- **Small dataset.** About 1 000 rows over 10.5 months, with no full year and **no December
  data**. December predictions extrapolate the linear `month` trend.
- **`month` is treated as a straight line** in the chosen model, but the real monthly risk
  pattern is not monotonic. More data may let the seasonal spline version win.
- **The PM2.5 = 600 rule** is an assumption (a sentinel code). Confirm it with the data provider.
- **The 80 % recall target** is illustrative, not a health guideline.
- **The model is trained on the training period only.** It is not refit on the hold-out months,
  so it does not include the most recent data.
- **Probability calibration** was measured (Brier ≈ 0.15) but not explicitly tuned.

**Possible next steps**

1. Collect a full year or more and repeat the baseline vs engineered comparison.
2. Add lag features (yesterday's PM2.5, a 3-day rolling mean) per region.
3. Try tree-based models (e.g. gradient boosting) under the same temporal validation.
4. After final evaluation, refit on **all** data, including the hold-out period, for deployment.
5. Agree the recall/precision trade-off with domain experts and set the threshold from that.

---

## 14. Change log

| Stage | What was done |
|-------|---------------|
| Data inspection | Found duplicates, messy region labels, PM2.5 = 600 placeholders, humidity = 145 %, missing values |
| Cleaning | Dropped duplicates, normalised regions, converted impossible values to NaN, derived `month` |
| Phase 1 modelling | PyCaret `compare_models` by AUC; Logistic Regression selected; CV AUC 0.885, hold-out AUC 0.888 |
| First app | Streamlit app with single and batch prediction using the PyCaret pipeline |
| Phase 2 training script | Rewrote `train_model.py` in scikit-learn: chronological split with a one-day label gap, expanding-window date CV, grid search over `C` and `class_weight`, baseline vs engineered features, recall-targeted threshold, extra validation views, hold-out predictions CSV |
| Script tidy-up | Fixed the wrong usage path in the docstring, added docstrings and comments, made the month-pipeline code readable, added `--help` formatting. Model output is unchanged |
| App alignment | Default threshold from training, matching cleaning rules, updated labels and captions |
| Dependencies | Removed PyCaret and category-encoders from `App/requirements.txt` |
| Artefacts | Regenerated `air_quality_high_risk_model.pkl`, `model_metrics.json`, `holdout_predictions.csv` |
| Documentation | Added this `PROJECT_DOCUMENTATION.md`; updated `App/README_local.md` |
| AirSense AI interface | Rebuilt `app.py` to the AirSense AI design: 7 pages, `style.css`, `.streamlit/config.toml`. Prototype placeholders were replaced with real model output, exact explanations, real history charts and real validation results |
| Dependency fix | Pinned `pyarrow==19.0.1`: pyarrow ≥ 22 needs NumPy 2, which broke Streamlit charts and tables with the pinned NumPy 1.26 / pandas 2.1. Raised `streamlit>=1.50` |
