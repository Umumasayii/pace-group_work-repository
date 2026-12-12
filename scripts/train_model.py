"""
Train and export the Logistic Regression model used by the Streamlit app.

Reproduces the cleaning + PyCaret setup from notebooks/air_quality_pycaret.ipynb,
trains Logistic Regression (chosen on AUC), refits it on 100 % of the data
and saves it as models/air_quality_high_risk_model.pkl (+ models/model_metrics.json).

Run from anywhere:
    python scripts/train_model.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
from pycaret.classification import (
    create_model,
    finalize_model,
    predict_model,
    pull,
    save_model,
    setup,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # make src/air_quality importable without installing

from air_quality.preprocessing import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    clean_training_data,
)

DATA = ROOT / "data" / "raw" / "air_quality_demo.csv"
MODELS_DIR = ROOT / "models"
MODEL_NAME = MODELS_DIR / "air_quality_high_risk_model"  # PyCaret adds ".pkl"


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    model_df = clean_training_data(pd.read_csv(DATA))

    setup(
        data=model_df,
        target=TARGET,
        train_size=0.8,
        categorical_features=CATEGORICAL_FEATURES,
        numeric_features=NUMERIC_FEATURES,
        numeric_imputation="median",
        normalize=True,
        fold_strategy="stratifiedkfold",
        fold=5,
        session_id=42,
        verbose=False,
    )

    lr = create_model("lr", verbose=False)
    cv = pull()                                  # 5-fold CV scores on the 80 % train split
    predict_model(lr, verbose=False)
    holdout = pull()                             # 20 % hold-out scores

    final = finalize_model(lr)                   # refit on 100 % of the data
    save_model(final, str(MODEL_NAME), verbose=False)

    metrics = {
        "model": "Logistic Regression",
        "cv_auc_mean": round(float(cv.loc["Mean", "AUC"]), 4),
        "cv_auc_std": round(float(cv.loc["Std", "AUC"]), 4),
        "holdout_auc": round(float(holdout["AUC"].iloc[0]), 4),
        "holdout_accuracy": round(float(holdout["Accuracy"].iloc[0]), 4),
        "holdout_recall": round(float(holdout["Recall"].iloc[0]), 4),
        "holdout_f1": round(float(holdout["F1"].iloc[0]), 4),
        "n_rows": int(len(model_df)),
        "positive_rate": round(float(model_df[TARGET].mean()), 4),
        "regions": sorted(model_df["region"].dropna().unique().tolist()),
    }
    (MODELS_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"Saved {MODEL_NAME}.pkl")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
