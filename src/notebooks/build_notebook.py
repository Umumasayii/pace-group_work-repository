"""Builds notebooks/air_quality_pycaret.ipynb. Run with --exec to execute the cells as a script instead."""
import json, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = HERE  # this script lives next to the notebook it builds

cells = [
("md", """# Air Quality – Data Cleaning & PyCaret Model Comparison
**Goal:** predict whether tomorrow will be a *high-risk* air-quality day.

* **Response (y):** `high_risk_next_day` (0/1) → binary target ⇒ **classification**
* **Predictors (X):** `pm25_today`, `temperature_c`, `humidity_pct`, `wind_kmh`, `region`, `month` (from `day`)"""),

("code", """import pandas as pd
import numpy as np

DATA = "../data/raw/kigali_districts_air_quality_2018_2026.csv"
raw = pd.read_csv(DATA)
print(raw.shape)
raw.head()"""),

("md", "## 1. Inspect anomalies"),

("code", """print("dtypes:\\n", raw.dtypes, "\\n")
print("Missing values:\\n", raw.isna().sum(), "\\n")
print("Exact duplicate rows:", raw.duplicated().sum(), "\\n")
print("Region labels:\\n", raw["region"].map(repr).value_counts(), "\\n")
print("Target balance:\\n", raw["high_risk_next_day"].value_counts(normalize=True).round(3), "\\n")
raw.describe().T"""),

("code", """# Values that are physically impossible / suspicious placeholder codes
print("pm25_today == 600 :", (raw.pm25_today == 600).sum(), "rows  (next-highest value is", raw.pm25_today[raw.pm25_today < 600].max(), ")")
print("humidity_pct > 100:", (raw.humidity_pct > 100).sum(), "rows  (all exactly", raw.humidity_pct[raw.humidity_pct > 100].unique(), ")")
raw[(raw.pm25_today == 600) | (raw.humidity_pct > 100)]"""),

("md", """**Anomalies found**

| # | Issue | Rows | Fix |
|---|-------|------|-----|
| 1 | Exact duplicate rows | 12 | drop |
| 2 | `region` inconsistent case / whitespace (`' north '`, `'south'`) | 16 | strip + Title-case |
| 3 | `pm25_today` = 600 (repeated placeholder, ~5× the real max of ~121; all labelled *not* high-risk) | 4 | set to NaN |
| 4 | `humidity_pct` = 145 % (impossible, >100 %) | 4 | set to NaN |
| 5 | Missing `pm25_today` / `humidity_pct` / `wind_kmh` | 8 / 11 / 20 | median imputation **inside** the PyCaret pipeline (fit on training folds only → no leakage) |
| 6 | `day` stored as text | – | parse to datetime, derive `month` |

Note: 9 `day + region` pairs appear twice with different readings – kept, since they could be different stations."""),

("md", "## 2. Clean"),

("code", """df = raw.copy()

# 1. duplicates
df = df.drop_duplicates().reset_index(drop=True)

# 2. region labels
df["region"] = df["region"].str.strip().str.title()

# 3 & 4. placeholder / impossible values -> missing
df.loc[df["pm25_today"] >= 600, "pm25_today"] = np.nan
df.loc[~df["humidity_pct"].between(0, 100), "humidity_pct"] = np.nan

# 6. dates -> month feature (day-of-month / weekday carry no physical meaning here)
df["day"] = pd.to_datetime(df["day"], format="%Y-%m-%d")
df["month"] = df["day"].dt.month

df["high_risk_next_day"] = df["high_risk_next_day"].astype(int)

print(df.shape)
print("Regions:", df.region.value_counts().to_dict())
print("Missing (to be imputed in pipeline):", df.isna().sum()[lambda s: s > 0].to_dict())
df.describe().T"""),

("code", """df.to_csv("../data/processed/air_quality_clean.csv", index=False)

# Quick look at which predictors relate to the target
print(df.groupby("high_risk_next_day")[["pm25_today", "temperature_c", "humidity_pct", "wind_kmh"]].mean().round(1))
print("\\nHigh-risk rate by region:\\n", df.groupby("region").high_risk_next_day.mean().round(2))"""),

("md", """## 3. PyCaret – classification
Why classification: the response `high_risk_next_day` is a 0/1 label, not a continuous quantity.
The classes are moderately imbalanced (~32 % positive), so models are ranked by **AUC** (threshold-independent) with **stratified** 10-fold CV, and F1/Recall are shown alongside."""),

("code", """from pycaret.classification import *

model_df = df.drop(columns=["day"])

s = setup(
    data=model_df,
    target="high_risk_next_day",
    train_size=0.8,
    categorical_features=["region"],
    numeric_features=["pm25_today", "temperature_c", "humidity_pct", "wind_kmh", "month"],
    numeric_imputation="median",
    normalize=True,
    fold_strategy="stratifiedkfold",
    fold=10,
    session_id=42,
    verbose=False,
)
pull()"""),

("code", """best_models = compare_models(sort="AUC", n_select=3)
comparison = pull()
comparison"""),

("md", "## 4. Tune the best model and check it on the hold-out set"),

("code", """# Ridge / linear SVM give no class probabilities -> take the best model that does
best = next(m for m in best_models if hasattr(m, "predict_proba"))
print("Selected:", best)
tuned = tune_model(best, optimize="AUC", n_iter=50, choose_better=True)
holdout = predict_model(tuned)   # 20 % hold-out, never seen during CV
pull()"""),

("code", """plot_model(tuned, plot="auc")
plot_model(tuned, plot="confusion_matrix")
try:
    plot_model(tuned, plot="feature")
except Exception as e:
    print("Feature-importance plot not available for this model:", e)"""),

("code", """final = finalize_model(tuned)          # refit on 100 % of the data
save_model(final, "../models/air_quality_high_risk_model")"""),
]


def to_notebook():
    nb_cells = []
    for kind, src in cells:
        lines = src.splitlines(keepends=True)
        if kind == "md":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                             "outputs": [], "source": lines})
    nb = {"cells": nb_cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
          "language": "python"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(NB_DIR, "air_quality_pycaret.ipynb")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", out)


def execute():
    import matplotlib
    matplotlib.use("Agg")
    os.chdir(NB_DIR)
    g = {"display": print}
    for kind, src in cells:
        if kind != "code":
            continue
        src = src.replace('plot_model(tuned, plot="', 'plot_model(tuned, save=True, plot="')
        lines = src.rstrip().splitlines()
        body, last = "\n".join(lines[:-1]), lines[-1]
        if last.startswith((" ", "\t")):
            exec(src, g)          # last line is inside a block -> run cell as-is
            print("-" * 80)
            continue
        exec(body, g)
        try:
            val = eval(last, g)
            if val is not None:
                print(val.to_string() if hasattr(val, "to_string") else val)
        except SyntaxError:
            exec(last, g)
        print("-" * 80)


if __name__ == "__main__":
    execute() if "--exec" in sys.argv else to_notebook()
