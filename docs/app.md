# Air Quality Risk Predictor – Streamlit App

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
| `src/air_quality/app.py` | Streamlit app (single prediction + CSV batch prediction) |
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

## Using the app
* **Single prediction** – enter today's readings and press *Predict*.
* **Batch prediction** – upload a CSV with `pm25_today, temperature_c, humidity_pct, wind_kmh, region`
  and `month` or `day` (YYYY-MM-DD). The same cleaning as training is applied
  (region labels tidied, PM2.5 = 600 and humidity > 100 % treated as missing). Results can be downloaded.
* **Decision threshold** (sidebar) – lower it to catch more high-risk days at the cost of more false alarms.
