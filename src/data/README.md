# Data

| Folder | Contents |
|--------|----------|
| `raw/` | Original source data. Treat it as read-only. |
| `processed/` | Cleaned outputs written by the notebook (e.g. `air_quality_clean.csv`). Git-ignored; regenerate them by running the notebook. |

## `raw/kigali_districts_air_quality_2018_2026.csv`: data dictionary

Daily air quality and weather for Kigali's three districts, extracted with Google Earth Engine.
9,645 rows (3,215 per district), 2018-01-01 to 2026-10-31, no missing values.

| Column | Type | Description |
|--------|------|-------------|
| `day` | date (YYYY-MM-DD) | Observation date; `month` is derived from it |
| `pm25_today` | float | PM2.5 (µg/m³): daily mean of NASA MERRA-2 surface aerosol mass, `(DUST2.5 + SALT2.5 + BC + 1.4·OC + 1.375·SO4) × 1e9` |
| `temperature_c` | float | 2 m air temperature (°C), ERA5-Land daily aggregate |
| `humidity_pct` | float | Relative humidity (%), from ERA5-Land temperature and dew point (Magnus formula) |
| `wind_kmh` | float | 10 m wind speed (km/h), `sqrt(u² + v²) × 3.6` from ERA5-Land |
| `region` | string | District: `Gasabo`, `Kicukiro` or `Nyarugenge` |
| `high_risk_next_day` | 0/1 | **Target**: 1 if the next day's PM2.5 is ≥ 15 µg/m³ (WHO 24-hour guideline) |

Rows were checked to be consecutive days per district; 6 non-consecutive boundary rows per district
were dropped (5 gap days in September 2025 and the final day), so the series has small gaps in 2025.
41.5 % of days are high-risk.

**Notes**
* MERRA-2 pixels are about 55–69 km and ERA5-Land pixels about 11 km, so the three districts have
  similar values; district is still used as a model feature (one-hot encoded).
* Modelling uses a chronological split (train 2018–2024, test 2025–2026), never a random one; see
  `src/air_quality/data.py`. Any lag or rolling features must be computed per district
  (`groupby("region")`) and must account for the 2025 gaps.
