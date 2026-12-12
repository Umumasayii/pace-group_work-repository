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
| `src/air_quality/app.py` | AirSense AI Streamlit app (7 pages, see below) |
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
Navigate with the sidebar. Every page uses the trained model, the project dataset and `model_metrics.json`.

| Page | What it does |
|------|--------------|
| **Overview** | Current inputs, tomorrow's high-risk probability, last 7 recorded days of PM2.5, shortcuts |
| **Risk forecast** | Enter today's readings → probability gauge; decision threshold slider; CSV **batch prediction** with download |
| **Explainable AI** | Exact per-input contributions of the Logistic Regression (coefficient × standardised value, region grouped) |
| **Scenario lab** | Move PM2.5 / temperature / humidity / wind sliders and compare against the last forecast (percentage-point change) |
| **Historical trends** | PM2.5 series per region over 7/30/90 days or all data, summary stats, CSV download |
| **Action center** | Audience-specific preparation guidance, driven by the current forecast vs. threshold (no notifications are sent) |
| **Model performance** | Hold-out and CV metrics, coefficients, pipeline steps, planned chronological validation |

* **Decision threshold** (Risk forecast page) – lower it to catch more high-risk days at the cost of more false alarms; it applies on every page.
* **Batch CSV** – columns `pm25_today, temperature_c, humidity_pct, wind_kmh, region` and `month` or `day` (YYYY-MM-DD).
  The same cleaning as training is applied (region labels tidied, PM2.5 ≥ 600 and humidity outside 0–100 % treated as missing).

See [deployment.md](deployment.md) for how changes reach the live Streamlit app.
