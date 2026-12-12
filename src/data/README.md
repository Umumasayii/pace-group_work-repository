# Data

| Folder | Contents |
|--------|----------|
| `raw/` | Original source data. Treat it as read-only. |
| `processed/` | Cleaned outputs written by the notebook (e.g. `air_quality_clean.csv`). Git-ignored; regenerate them by running the notebook. |

## `raw/air_quality_demo.csv`: data dictionary

| Column | Type | Description |
|--------|------|-------------|
| `day` | date (YYYY-MM-DD) | Observation date; `month` is derived from it |
| `pm25_today` | float | PM2.5 concentration today (µg/m³) |
| `temperature_c` | float | Temperature (°C) |
| `humidity_pct` | float | Relative humidity (%) |
| `wind_kmh` | float | Wind speed (km/h) |
| `region` | string | `North`, `South` or `East` |
| `high_risk_next_day` | 0/1 | **Target**: 1 if the following day is high-risk |

Known data-quality issues (duplicates, messy region labels, placeholder PM2.5 = 600 and humidity > 100 %)
and how they are fixed are documented in `src/notebooks/air_quality_pycaret.ipynb`.
