# PACE Group Work – Air Quality Risk Prediction

Group repository for the PACE AI training. This project predicts whether **tomorrow will be a
high-risk air-quality day** (`high_risk_next_day`) from today's PM2.5, temperature, humidity,
wind speed, region and month. It uses PyCaret for model selection and Streamlit for the web app.

## Project structure

```
pace-group_work-repository/
├── .github/workflows/          # CI: runs the tests on every push and pull request
├── .streamlit/                 # Streamlit server/theme settings
├── docs/
│   └── app.md                  # Web app and model details
├── src/
│   ├── air_quality/            # Python package: all project code
│   │   ├── config.py           # File paths (data, models)
│   │   ├── preprocessing.py    # Data cleaning used by BOTH training and the app
│   │   ├── train.py            # Retrain + export the model and metrics
│   │   └── app.py              # Streamlit web application
│   ├── data/
│   │   ├── raw/                # Original, untouched data (never edit by hand)
│   │   │   └── air_quality_demo.csv
│   │   ├── processed/          # Cleaned data produced by the notebook (git-ignored)
│   │   └── README.md           # Data dictionary
│   ├── models/                 # Trained model artefacts
│   │   ├── air_quality_high_risk_model.pkl
│   │   └── model_metrics.json
│   ├── notebooks/              # Exploration, cleaning & model comparison
│   │   ├── air_quality_pycaret.ipynb
│   │   └── build_notebook.py   # Regenerates the notebook from source
│   └── tests/                  # pytest test suite
├── Dockerfile                  # Container image for the app
├── pyproject.toml              # Package metadata + pytest settings
├── requirements.txt            # Dependencies (also installs src/air_quality)
├── requirements-dev.txt        # + Jupyter and pytest for development
└── README.md
```

Only `src/air_quality/` is packaged when installed; `data/`, `models/`, `notebooks/` and
`tests/` sit beside it inside `src/` and are found through `src/air_quality/config.py`.

## Getting started

Requires **Python 3.11** (PyCaret 3.3.2 does not support 3.12+). Run all commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # or requirements.txt for the app only
```

Both requirements files install the `air_quality` package from `src/` in editable mode,
so code changes take effect without reinstalling.

| Task | Command |
|------|---------|
| Run the web app | `streamlit run src/air_quality/app.py` |
| Run the tests | `pytest` |
| Retrain the model | `python -m air_quality.train` |
| Run the app in Docker | `docker build -t air-quality-app .` then `docker run -p 8501:8501 air-quality-app` |
| Explore the analysis | open `src/notebooks/air_quality_pycaret.ipynb` (run it from the `src/notebooks/` folder) |
| Regenerate the notebook | `python src/notebooks/build_notebook.py` ⚠️ overwrites the notebook and its outputs |

## Model summary

Logistic Regression, selected on AUC with PyCaret `compare_models`.
5-fold CV AUC **0.885 ± 0.038**, hold-out AUC **0.888**, accuracy 83.3 %, recall 67.7 %.
Full metrics are in [`src/models/model_metrics.json`](src/models/model_metrics.json); details are in [`docs/app.md`](docs/app.md).

## Contributing

1. Create a branch: `git checkout -b feature/<short-description>`
2. Keep raw data in `src/data/raw/`, notebooks in `src/notebooks/`, tests in `src/tests/`,
   and all Python code in `src/air_quality/`. Add new file paths to `config.py` instead of hard-coding them.
3. Change cleaning rules **only** in `src/air_quality/preprocessing.py` so training and the app stay
   in sync, then retrain the model. (The notebook keeps its own copy of the cleaning steps as
   documentation; update it too.)
4. Run `pytest` before pushing; CI runs it on every pull request.
5. Clear large notebook outputs before committing where possible.
6. Open a pull request to `main` for review.
