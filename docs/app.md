# AirSense AI – Streamlit App

Predicts whether **tomorrow will be a high-risk air-quality day** (`high_risk_next_day`)
from today's PM2.5, temperature, humidity, wind speed, region and month.

## Model
* **Logistic Regression**: tied with Ridge and LDA for the best AUC in PyCaret's `compare_models` (≈0.887); chosen because it gives probabilities.
* PyCaret pipeline: median imputation → one-hot `region` → standard scaling → Logistic Regression.
* Scores (see `src/models/model_metrics.json`): 5-fold CV AUC **0.885 ± 0.038**, hold-out AUC **0.888**,
  hold-out accuracy 83.3 %, recall 67.7 %.
* Final model is refit on 100 % of the cleaned data (957 rows).

## Files
| File | Purpose |
|------|---------|
| `src/air_quality/app.py` | Streamlit app: page layout and widgets (single page) |
| `src/air_quality/services/prediction.py` | Model loading, input validation, single/batch prediction, contributions |
| `src/air_quality/ui/` | HTML templates, `static/css/styles.css`, `static/assets/logo.svg`, `render.py` |
| `src/air_quality/evaluate.py` | Forecast-style evaluation, writes `src/models/evaluation.json` |
| `src/air_quality/compare.py` | 15-model PyCaret `compare_models()` leaderboard, writes `src/models/model_comparison.json` |
| `src/models/air_quality_high_risk_model.pkl` | Exported Logistic Regression pipeline |
| `src/models/model_metrics.json` | CV / hold-out metrics shown in the app sidebar |
| `src/air_quality/train.py` | Re-creates the cleaning + PyCaret setup and re-exports the model |
| `src/air_quality/config.py` | File paths for data and models |
| `src/air_quality/preprocessing.py` | Cleaning rules shared by the app and training |
| `requirements.txt` | Pinned dependencies (Python 3.11) |

## Run locally
From the repository root:
```bash
pip install -r requirements.txt
streamlit run src/air_quality/app.py
```

To retrain / re-export the model:
```bash
python -m air_quality.train
```

## Architecture

Native Streamlit widgets (inputs, buttons, tabs) are styled by an external stylesheet; HTML templates only
present results. Every button therefore runs Python directly – no custom component or separate API is needed,
and the app deploys unchanged on Streamlit Community Cloud. CSS targets only our own `.as-*` classes, Streamlit
`data-testid` attributes and the `.st-key-<key>` classes of keyed widgets, never generated class names.
Templates are rendered with `st.markdown(..., unsafe_allow_html=True)` because `st.html` strips `<style>` and `<svg>`;
every value inserted into a template is HTML-escaped.

## Using the app
* All four measurements start at **0** (real values, not placeholders) and the forecast for those values is shown
  on load. Type a number or use the **−/+** buttons, then **Predict Air Quality**. Values outside the valid range
  are rejected by the input or shown as a validation message.
* **Light and dark mode:** the app follows the visitor's system setting; they can switch in the ⋮ menu
  (System / Light / Dark). Colours are CSS tokens written as `light-dark(light, dark)`, so the switch is instant.
* The probability comes from `predict_proba`; the class uses the model's threshold (`threshold` in
  `model_metrics.json`, default 0.50 = `LogisticRegression.predict`).
* **Show More** reveals: prediction insights, scenario analysis, model performance, model comparison, batch prediction,
  about the model.

## Evaluation
`python -m air_quality.evaluate` (≈1 min) writes `src/models/evaluation.json`:
* chronological 80:20 hold-out by date with a one-day gap (the target is the next day, so the last training day is dropped),
* walk-forward (expanding-window) CV with 5 folds on the training period – also used to tune the engineered model,
* LOOCV on the training period (supplementary; ignores time order),
* baseline (deployed architecture) vs. engineered model (squares + pairwise interactions, cyclical month, tuned C).

It does not change the deployed model. Metrics that were never computed show as *Not evaluated yet*.

## Model comparison
`python -m air_quality.compare` (≈1 min) runs PyCaret `compare_models()` on 15 classifiers (Logistic Regression,
Ridge, LDA, QDA, Naive Bayes, KNN, Decision Tree, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, linear SVM,
RBF SVM, MLP and a dummy baseline) with exactly the same cleaning, split and pipeline as `air_quality.train`, and
writes `src/models/model_comparison.json`. For each model it stores the 5-fold CV scores and the hold-out test scores;
test AUC and average precision come from each model's scores (decision function for Ridge and linear SVM).
Models are ranked on CV AUC; Logistic Regression is first and is the deployed model, and its row reproduces
`model_metrics.json`. The app shows the result in a pop-up from the **See model comparison** button at the top of the page, and under
**Show More → Model comparison**. XGBoost, CatBoost and
LightGBM are not in `requirements.txt`, so they are not compared.
