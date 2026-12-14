"""
Train and export the Logistic Regression model used by the Streamlit app.

Data: daily PM2.5 and weather for Kigali's three districts (2018-2026, Google Earth Engine).
Split: chronological, train on 2018-2024 and test on 2025-2026 (see air_quality.data), with
walk-forward cross-validation on the training years. The model is then refit on all rows
and saved as src/models/air_quality_high_risk_model.pkl (+ model_metrics.json).

Run (after `pip install -r requirements.txt`, which installs this package):
    python -m air_quality.train
"""
import json

from pycaret.classification import create_model, finalize_model, get_config, predict_model, pull, save_model
from sklearn.metrics import average_precision_score

from air_quality.config import METRICS_PATH, MODEL_NAME, MODELS_DIR
from air_quality.data import load_labelled, period, pycaret_setup, split_by_date
from air_quality.preprocessing import TARGET


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_labelled()
    train, test = split_by_date(df)
    pycaret_setup(train, test)

    lr = create_model("lr", verbose=False)
    cv = pull()                                  # walk-forward CV scores on the training years
    predict_model(lr, verbose=False)
    holdout = pull()                             # scores on the test years
    proba = lr.predict_proba(get_config("X_test_transformed"))[:, 1]
    ap = average_precision_score(get_config("y_test_transformed"), proba)

    final = finalize_model(lr)                   # refit on all years for the app
    save_model(final, str(MODELS_DIR / MODEL_NAME), verbose=False)

    metrics = {
        "model": "Logistic Regression",
        "dataset": "Kigali districts air quality 2018-2026 (Google Earth Engine)",
        "split": "chronological",
        "train_period": period(train),
        "test_period": period(test),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "cv_folds": "walk-forward, 5 folds",
        "cv_auc_mean": round(float(cv.loc["Mean", "AUC"]), 4),
        "cv_auc_std": round(float(cv.loc["Std", "AUC"]), 4),
        "holdout_auc": round(float(holdout["AUC"].iloc[0]), 4),
        "holdout_accuracy": round(float(holdout["Accuracy"].iloc[0]), 4),
        "holdout_recall": round(float(holdout["Recall"].iloc[0]), 4),
        "holdout_precision": round(float(holdout["Prec."].iloc[0]), 4),
        "holdout_f1": round(float(holdout["F1"].iloc[0]), 4),
        "holdout_average_precision": round(float(ap), 4),
        "n_rows": int(len(df)),
        "positive_rate": round(float(df[TARGET].mean()), 4),
        "threshold": 0.5,                        # LogisticRegression.predict() cut-off, used by the app
        "regions": sorted(df["region"].dropna().unique().tolist()),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(f"Saved {MODELS_DIR / MODEL_NAME}.pkl")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
