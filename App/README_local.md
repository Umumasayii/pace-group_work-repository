# AirSense AI – Air Quality Risk App (Streamlit)

Predicts whether **tomorrow will be a high-risk air-quality day** (`high_risk_next_day`)
from today's PM2.5, temperature, humidity, wind speed, region and month.

Full write-up (cleaning, feature engineering, validation, results):
[`../PROJECT_DOCUMENTATION.md`](../PROJECT_DOCUMENTATION.md)

## Model
* **Logistic Regression** (scikit-learn pipeline): median imputation → standard scaling / one-hot `region` → LR
  (`C=1.0`, `class_weight='balanced'`).
* Chosen over an engineered-feature version (polynomial interactions + seasonal splines) on
  **time-ordered** cross-validation (average precision 0.787 vs 0.760).
* Trained on dates before **2025-09-13**; evaluated once on the later hold-out (Sep–Nov 2025, 192 rows):
  AUC **0.908**, accuracy 80.2 %, recall **92.6 %**, precision 65.6 %.
* Decision threshold **0.509**, chosen for ≥ 80 % recall on validation.

## Files
| File | Purpose |
|------|---------|
| `app.py` | AirSense AI app: Overview, Risk forecast (+ batch CSV), Explainable AI, Scenario lab, Historical trends, Action center, Model performance |
| `style.css` | AirSense AI visual design (theme colours live in `../.streamlit/config.toml`) |
| `train_model.py` | Cleans data, validates over time, tunes, exports the model |
| `air_quality_high_risk_model.pkl` | Exported scikit-learn pipeline |
| `model_metrics.json` | Validation/hold-out metrics and threshold shown in the app |
| `holdout_predictions.csv` | Per-row hold-out probabilities |
| `requirements.txt` | Pinned dependencies |

## Run locally
From the repository root:
```bash
pip install -r App/requirements.txt
streamlit run App/app.py
```

To retrain / re-export the model (~1 min; add `--skip-loocv` to speed up):
```bash
python App/train_model.py
```

## Using the app
Navigate with the sidebar (or open a page directly with `?page=predict`, `?page=model`, …).
* **Risk forecast** – enter today's readings and press *Generate forecast*; the result is shared by
  the Overview, Explainable AI, Scenario lab and Action center pages.
* **Batch prediction** – upload a CSV with `pm25_today, temperature_c, humidity_pct, wind_kmh, region`
  and `month` or `day` (YYYY-MM-DD). The same cleaning as training is applied
  (region labels tidied; PM2.5 ≥ 600 or < 0, humidity outside 0–100 %, negative wind treated as missing).
* **Decision threshold** (Risk forecast page) – defaults to the trained threshold; lower it to catch more
  high-risk days at the cost of more false alarms.
