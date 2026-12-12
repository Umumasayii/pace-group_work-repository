# Updating the live Streamlit app

The app is deployed on **Streamlit Community Cloud** from this GitHub repository.
Streamlit Cloud watches **one branch** (normally `main`) and **redeploys automatically**
a minute or two after every push to that branch. Nothing else needs to be triggered.

## Streamlit Cloud settings (check once at share.streamlit.io → app → ⋮ → Settings)
| Setting | Value |
|---------|-------|
| Repository | `Umumasayii/pace-group_work-repository` |
| Branch | `main` |
| Main file path | `src/air_quality/app.py` |
| Python version (Advanced settings) | **3.11** (PyCaret 3.3.2 does not install on 3.12+) |

Streamlit Cloud installs `requirements.txt` from the repository root and reads the theme
from `.streamlit/config.toml`. The Python version can only be changed by deleting and
re-deploying the app (same URL can be kept by choosing the same custom subdomain).

## Team workflow (avoids conflicts and broken deploys)
1. Start from an up-to-date `main`:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feature/<short-name>
   ```
2. Make changes, then test locally from the repository root:
   ```bash
   pip install -r requirements.txt pytest
   pytest
   streamlit run src/air_quality/app.py
   ```
3. Commit and push the branch:
   ```bash
   git add -A
   git commit -m "Describe the change"
   git push -u origin feature/<short-name>
   ```
4. Open a pull request into `main` on GitHub. CI (`.github/workflows/ci.yml`) runs the tests.
5. Merge only when CI is green. The merge is a push to `main` → Streamlit Cloud redeploys.

If GitHub reports a conflict, update your branch before merging:
```bash
git checkout feature/<short-name>
git pull origin main        # merge the latest main into your branch
# fix any files git marks as conflicted, then:
git add -A
git commit
git push
```

## If the deployed app shows an error
* Open the app → **Manage app** (bottom right) → logs.
* `ModuleNotFoundError` for a package → add it to `requirements.txt`.
* Install fails on PyCaret → Python version is not 3.11 (see above).
* Model file not found → `src/models/air_quality_high_risk_model.pkl` must be committed.
