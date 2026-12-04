# Isolation Forest Anomaly Explorer

Upload a CSV (or pick an example), move the **contamination** and **n_estimators** sliders, and watch
the flagged anomalies update live in a Plotly scatter plot, a score histogram and a "most anomalous rows"
table. Back-end: Flask + scikit-learn `IsolationForest`. Front-end: Plotly.js, no build step.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                          # http://localhost:5000
```
The first example loads automatically. Try the three examples, then upload your own file.
Plotly.js is loaded from `cdn.plot.ly`, so the browser needs internet access.

## Using the app
1. **Data**: choose an example or drop in a CSV (max 10 MB / 100,000 rows). Non-numeric columns are ignored and listed.
2. **Columns**: tick the columns the model should use; pick the two columns for the X/Y axes of the plot.
3. **Model**: `contamination` (expected share of anomalies, or *auto*) and `n_estimators`. Every change re-runs the model (debounced, no page reload; stale requests are cancelled). Zoom is preserved while you tune.
4. Read the results: red diamonds are anomalies; hover shows the row, its score and values. "Shade normal points by score" reveals borderline points. The histogram shows where the threshold cuts the score distribution. The table names the column that makes each top row unusual.

**CSV format:** a header row plus at least two numeric columns. Missing values are filled with the column median (the count of affected rows is shown). Example:
```csv
temperature,pressure,vibration
70.2,101.1,0.51
71.0,101.3,0.48
```

## How the parameters affect results
Measured with `python scripts/tuning_experiment.py` on the bundled data (anomalies were injected, so the true labels are known).

**contamination only moves the cut-off; the scores do not change.** Set it near the true anomaly rate:

| Clusters + outliers (true rate 4%) | flagged | precision | recall | F1 |
|---|---|---|---|---|
| 1% | 5 | 1.00 | 0.25 | 0.40 |
| 2% | 10 | 1.00 | 0.50 | 0.67 |
| **4%** | 20 | 0.90 | 0.90 | **0.90** |
| 10% | 50 | 0.40 | 1.00 | 0.57 |
| 20% | 100 | 0.20 | 1.00 | 0.33 |

Too low = missed anomalies; too high = a flood of false alarms. If the real rate is unknown, use the histogram: pick a threshold in the gap between the main mass and the tail, or use *auto* (threshold 0.5).

**n_estimators trades runtime for stability.** Same data, 10 random seeds:

| trees | ROC-AUC (mean ± std) | top-20 list overlap between seeds |
|---|---|---|
| 5 | 0.991 ± 0.006 | 0.73 |
| 10 | 0.996 ± 0.002 | 0.88 |
| 50 | 0.998 ± 0.001 | 0.93 |
| 100 | 0.998 ± 0.001 | 0.95 |
| 300 | 0.998 ± 0.000 | 0.96 |

Few trees give noisy scores and a ranking that changes from run to run; beyond ~100 the gain is small. The app fixes `random_state=42`, so results are reproducible.

**Reading scores:** scores are in (0, 1]; roughly 0.5 is typical, values toward 1 are clear outliers. Isolation Forest does not need feature scaling, but it only sees the columns you tick: an irrelevant column (e.g. an ID) can hide real anomalies.

## API
| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/api/examples` | | `[{id, title, description}]` |
| POST | `/api/upload` | multipart `file` **or** `{"example": id}` | `{dataset_id, name, n_rows, columns, skipped, data}` |
| POST | `/api/detect` | `{dataset_id, features[], contamination (0–0.5] or "auto", n_estimators 1–1000}` | `{n_rows, n_anomalies, threshold, n_imputed_rows, scores[], labels[], top[]}` |
| GET | `/healthz` | | `{"status":"ok"}` |

Uploaded data is held in a small in-memory cache so slider changes only send parameters. If the server no longer has it
(restart, another worker), `/api/detect` answers `410` and the page re-uploads and retries automatically.

## Tests
```bash
python -m unittest discover -s tests     # API, validation, contamination/threshold behaviour, imputation
python scripts/make_examples.py          # regenerate the example CSVs (deterministic)
```

## Deploy
The app is a standard WSGI app. Run **one worker with threads** (the dataset cache is per process; more workers still work thanks to the 410 retry, but cost extra re-uploads).

**Render (free tier):** push this folder to GitHub → *New → Web Service* → pick the repo. `render.yaml` supplies the build and start commands (or enter them manually: build `pip install -r requirements.txt`, start `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 60`). Your public URL appears when the build finishes.

**Docker / Google Cloud Run / Fly.io / Hugging Face Spaces (Docker):**
```bash
docker build -t anomaly-explorer .
docker run -p 8080:8080 anomaly-explorer                       # http://localhost:8080
gcloud run deploy anomaly-explorer --source . --allow-unauthenticated --region <region>   # Cloud Run
```
For Hugging Face Spaces add `app_port: 8080` to the Space's README header.

**Heroku / Railway:** the `Procfile` is picked up automatically (`git push heroku main`).

## Project layout
```
app.py            Flask routes, input validation
detector.py       CSV parsing, Isolation Forest, explanations, dataset cache
static/           index.html, app.js (Plotly UI), style.css
examples/         3 sample CSVs + examples.json   scripts/  data generator, tuning experiment
tests/            unittest suite                  Procfile, Dockerfile, render.yaml  deployment
```

## Limitations
- Unsupervised: there are no "correct" labels, so choose contamination with domain knowledge.
- Isolation Forest handles numeric tabular data only, and 2-D plots show two columns at a time (the model uses all ticked columns).
- Limits: 10 MB / 100,000 rows per upload, which keeps interactive latency low on small free instances.
