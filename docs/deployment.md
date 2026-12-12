# Deployment guide

The app is a single Streamlit service. The trained model (`src/models/air_quality_high_risk_model.pkl`)
is committed to the repository, so deploying does **not** require training. The app needs no
database, API keys or secrets.

| Option | Best for | Cost | Effort |
|--------|----------|------|--------|
| [1. Streamlit Community Cloud](#1-streamlit-community-cloud-recommended-for-demos) | Class demos, sharing a public link | Free | ~5 min, no server |
| [2. Docker on your own server](#2-docker-on-your-own-server-or-vm) | Full control, internal use | Server cost | ~15 min |
| [3. Managed container platform](#3-managed-container-platform-example-google-cloud-run) | Production, auto-scaling, HTTPS | Pay per use | ~20 min |

All options run the same thing: `streamlit run src/air_quality/app.py` on **Python 3.11**.

---

## 1. Streamlit Community Cloud (recommended for demos)

Free hosting from Streamlit, deployed straight from GitHub.

**Before you start:** you need a Streamlit Community Cloud account (sign in with GitHub at
<https://share.streamlit.io>). The GitHub account you use must have access to this repository.

1. Go to <https://share.streamlit.io> and click **Create app**, then choose to deploy from GitHub.
2. Fill in:

   | Field | Value |
   |-------|-------|
   | Repository | `Umumasayii/pace-group_work-repository` |
   | Branch | `main` |
   | Main file path | `src/air_quality/app.py` |
   | App URL | choose a name, e.g. `air-quality-risk` |

3. Open **Advanced settings** and set **Python version** to **3.11**.
   This is required: PyCaret 3.3.2 does not install on 3.12 or later.
4. Click **Deploy**. The first build installs PyCaret and takes several minutes.

How it fits this repo:

- Dependencies come from `requirements.txt` at the repository root. Its last line (`-e .`)
  installs the `air_quality` package from `src/`.
- `packages.txt` installs `libgomp1`, a system library LightGBM needs (PyCaret imports LightGBM).
- `.streamlit/config.toml` (theme and server settings) is picked up automatically.

**Updating:** every push to `main` redeploys the app automatically.

---

## 2. Docker on your own server or VM

Works on any Linux machine with Docker: a cloud VM, a university server or your own laptop.

```bash
git clone https://github.com/Umumasayii/pace-group_work-repository.git
cd pace-group_work-repository

docker build -t air-quality-app .
docker run -d --name air-quality --restart unless-stopped -p 80:8501 air-quality-app
```

The app is now at `http://<server-ip>/`. To check it:

```bash
docker ps                                      # STATUS should become "(healthy)"
curl http://localhost/_stcore/health           # prints "ok"
docker logs -f air-quality                     # live logs
```

What the image contains: Python 3.11, the pinned dependencies, the `air_quality` package and
the trained model. It runs as a non-root user and has a built-in health check. Data, notebooks
and tests are left out (see `.dockerignore`).

**HTTPS:** for a public site, put a reverse proxy such as Caddy or Nginx in front of the
container to handle TLS certificates. Proxy to port 8501, and make sure it forwards WebSocket
connections, which Streamlit needs.

**Updating:**

```bash
git pull
docker build -t air-quality-app .
docker rm -f air-quality
docker run -d --name air-quality --restart unless-stopped -p 80:8501 air-quality-app
```

---

## 3. Managed container platform (example: Google Cloud Run)

Any platform that runs a Dockerfile works the same way, for example Google Cloud Run,
AWS App Runner, Azure Container Apps, Render or Railway. Configure each with:

- **Build:** the `Dockerfile` at the repository root
- **Container port:** `8501`
- **Health check path:** `/_stcore/health`
- **Memory:** at least 1 GB. PyCaret and its dependencies are large.

Example with Google Cloud Run (requires the [gcloud CLI](https://cloud.google.com/sdk/docs/install)
and a Google Cloud project with billing enabled):

```bash
gcloud run deploy air-quality-app \
  --source . \
  --port 8501 \
  --memory 2Gi \
  --region europe-west1 \
  --allow-unauthenticated
```

Cloud Run builds the image from the `Dockerfile`, deploys it and prints an HTTPS URL.
Remove `--allow-unauthenticated` to make the app private to your Google Cloud project.

---

## Team workflow (no conflicts, no broken deploys)

Streamlit Cloud only redeploys the branch it is set to (normally `main`). Work on a branch and merge through a pull request:

```bash
git checkout main
git pull origin main                 # start from the latest main
git checkout -b feature/<short-name>
# ... edit, then test from the repository root:
pytest
streamlit run src/air_quality/app.py
git add -A
git commit -m "Describe the change"
git push -u origin feature/<short-name>
```

Open a pull request into `main`, wait for CI to pass, then merge. If GitHub reports a conflict,
run `git pull origin main` on your branch, fix the files git marks as conflicted, then
`git add -A`, `git commit` and `git push`.

## Updating the model in production

1. Retrain locally: `python -m air_quality.train`. This rewrites the `.pkl` and `model_metrics.json`
   files in `src/models/`.
2. Refresh the results shown in the app: `python -m air_quality.evaluate` and
   `python -m air_quality.compare` (rewrite `src/models/evaluation.json` and `model_comparison.json`).
3. Run `pytest` to confirm the new model loads and predicts.
4. Commit the changed files in `src/models/` and open a pull request.
5. After it is merged, redeploy: automatic on Streamlit Cloud, or rebuild the image (options 2 and 3).

The model file only loads with the library versions it was trained with. Keep the pinned versions
in `requirements.txt` unchanged unless you also retrain.

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| Build fails installing `pycaret` | Python version is not 3.11. Set it to 3.11 (Streamlit Cloud: *Advanced settings*). |
| `ModuleNotFoundError: No module named 'air_quality'` | The package was not installed. Make sure `requirements.txt` still ends with `-e .` and the app is started from the repository root. |
| `ModuleNotFoundError: No module named 'six'` | Old `requirements.txt`. Pull the latest `main`. |
| `OSError: libgomp.so.1` | The system library for LightGBM is missing. Streamlit Cloud: keep `packages.txt`. Docker: already in the image. |
| `ImportError` in `pyarrow/lib.pyx` when a chart or table is shown | pyarrow 26+ needs NumPy 2, but the model needs NumPy 1.26. Keep `pyarrow>=19,<26` in `requirements.txt`, then **Manage app → ⋮ → Reboot app**. |
| App shows "Model file not found" | `src/models/` was not included in the deployment. Check that the `.pkl` is committed. |
| App restarts or is killed under load | Not enough memory. Give the container at least 1–2 GB. |
| Page loads but stays blank behind a proxy | The proxy is not forwarding WebSockets. Enable WebSocket support for the app's path. |
