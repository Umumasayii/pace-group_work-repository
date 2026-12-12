"""
Compare 15 classifiers with PyCaret's compare_models() and save the leaderboard.

Uses exactly the same cleaning and PyCaret setup as air_quality.train (80/20 stratified
split, median imputation, one-hot region, scaling, stratified 5-fold CV, session_id=42),
so the Logistic Regression row reproduces the deployed model's scores.

For every model it records:
* the 5-fold cross-validated scores from compare_models() (CV ranking), and
* the scores on the 20 % hold-out set from predict_model(), plus average precision.

Writes src/models/model_comparison.json, shown in the app under
Show More -> Model comparison. The deployed model is not changed.

Run from the repository root:
    python -m air_quality.compare
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from pycaret.classification import compare_models, get_config, predict_model, pull, setup
from sklearn.metrics import average_precision_score, roc_auc_score

from air_quality.config import COMPARISON_PATH, RAW_DATA_PATH
from air_quality.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET, clean_training_data

# 15 PyCaret classifiers. Left out: xgboost / catboost (not in requirements), lightgbm (its native
# library is not in requirements and crashes on some Windows builds) and gpc (slow, adds nothing here).
MODELS = ["lr", "ridge", "lda", "qda", "nb", "knn", "dt", "rf", "et", "ada", "gbc",
          "svm", "rbfsvm", "mlp", "dummy"]
WINNER = "lr"          # the deployed model (air_quality.train)
SORT = "AUC"           # selection metric


def _ranking_scores(model, X) -> np.ndarray:
    """Positive-class score used for AUC / AP: predict_proba where the model has it, otherwise
    decision_function (Ridge, linear SVM). PyCaret falls back to hard labels for those models,
    which understates their AUC, so both ranking metrics are computed here the same way for all."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:      # e.g. SVC without probability=True exposes the method but fails
            pass
    return model.decision_function(X)


def main() -> None:
    data = clean_training_data(pd.read_csv(RAW_DATA_PATH))
    setup(data=data, target=TARGET, train_size=0.8, categorical_features=CATEGORICAL_FEATURES,
          numeric_features=NUMERIC_FEATURES, numeric_imputation="median", normalize=True,
          fold_strategy="stratifiedkfold", fold=5, session_id=42, verbose=False)

    models = compare_models(include=MODELS, sort=SORT, n_select=len(MODELS), turbo=False, verbose=False)
    cv = pull()                                   # leaderboard: one row per model id, CV means
    missing = set(MODELS) - set(cv.index)
    if missing:                                   # compare_models() skips models that error out
        raise RuntimeError(f"compare_models() could not train: {sorted(missing)}")

    X_test = get_config("X_test_transformed")
    y_test = get_config("y_test_transformed").to_numpy()

    rows = []
    for model_id, model in zip(cv.index, models):
        predict_model(model, verbose=False)
        test = pull().iloc[0]                     # hold-out scores at the default 0.5 cut-off
        scores = _ranking_scores(model, X_test)
        rows.append({
            "id": model_id,
            "name": cv.loc[model_id, "Model"],
            "cv": {k: round(float(cv.loc[model_id, c]), 4) for k, c in
                   [("accuracy", "Accuracy"), ("auc", "AUC"), ("recall", "Recall"), ("precision", "Prec."),
                    ("f1", "F1"), ("kappa", "Kappa"), ("mcc", "MCC")]},
            "test": {k: round(float(test[c]), 4) for k, c in
                     [("accuracy", "Accuracy"), ("recall", "Recall"), ("precision", "Prec."),
                      ("f1", "F1"), ("kappa", "Kappa"), ("mcc", "MCC")]}
                    | {"auc": round(float(roc_auc_score(y_test, scores)), 4),
                       "average_precision": round(float(average_precision_score(y_test, scores)), 4)},
            "train_seconds": round(float(cv.loc[model_id, "TT (Sec)"]), 3),
        })

    report = {
        "generated": date.today().isoformat(),
        "method": "PyCaret compare_models(): stratified 80/20 split, 5-fold stratified CV on the 80 %, "
                  "hold-out scores on the 20 %; cut-off 0.5",
        "sort": "cv.auc",
        "winner": WINNER,
        "train_rows": int(len(get_config("X_train"))),
        "test_rows": int(len(X_test)),
        "models": rows,
    }
    COMPARISON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {COMPARISON_PATH}")
    print(cv[["Model", "Accuracy", "AUC", "Recall", "Prec.", "F1"]].to_string())


if __name__ == "__main__":
    main()
