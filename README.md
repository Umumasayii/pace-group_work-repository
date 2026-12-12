# PACE Group Work – Air Quality Risk Prediction

Group repository for the PACE AI training. This project predicts whether **tomorrow will be a
high-risk air-quality day** (`high_risk_next_day`) from today's PM2.5, temperature, humidity,
wind speed, region and month. It uses PyCaret for model selection and Streamlit for the web app.

## Project structure

```
pace-group_work-repository/
├── app/                    # Streamlit web application
│   ├── app.py
│   └── README.md
├── data/
│   ├── raw/                # Original, untouched data (never edit by hand)
│   │   └── air_quality_demo.csv
│   ├── processed/          # Cleaned data produced by the notebook (git-ignored)
│   └── README.md           # Data dictionary
├── models/                 # Trained model artefacts
│   ├── air_quality_high_risk_model.pkl
│   └── model_metrics.json
├── notebooks/              # Exploration, cleaning & model comparison
│   └── air_quality_pycaret.ipynb
├── scripts/                # Reproducible command-line scripts
│   ├── train_model.py      # Retrain + export the model and metrics
│   └── build_notebook.py   # Regenerate the notebook from source
├── requirements.txt
└── README.md
```

## Getting started

Requires **Python 3.11** (PyCaret 3.3.2 does not support 3.12+). Run all commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

| Task | Command |
|------|---------|
| Run the web app | `streamlit run app/app.py` |
| Retrain the model | `python scripts/train_model.py` |
| Explore the analysis | open `notebooks/air_quality_pycaret.ipynb` (run it from the `notebooks/` folder) |
| Regenerate the notebook | `python scripts/build_notebook.py` ⚠️ overwrites the notebook and its outputs |

## Model summary

Logistic Regression, selected on AUC with PyCaret `compare_models`.
5-fold CV AUC **0.885 ± 0.038**, hold-out AUC **0.888**, accuracy 83.3 %, recall 67.7 %.
Full metrics are in [`models/model_metrics.json`](models/model_metrics.json); details are in [`app/README.md`](app/README.md).

## Contributing

1. Create a branch: `git checkout -b feature/<short-description>`
2. Keep raw data in `data/raw/`, notebooks in `notebooks/`, reusable code in `scripts/`.
3. Clear large notebook outputs before committing where possible.
4. Open a pull request to `main` for review.
