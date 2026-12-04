# CreditWise AI

A React + TypeScript research workspace for explainable loan-default prediction, with animated signal graphics, page transitions, a three-step applicant form, private browser history, and real FastAPI integration.

**Status:** The UI and backend are implemented. No Home Credit dataset was provided, so no production model, experimental scores, or completed research conclusions are claimed. Missing-data states are intentional. Synthetic fixtures are confined to tests and never presented as Home Credit observations.

## Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --reload
```

In another terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open http://127.0.0.1:5173. API documentation: http://127.0.0.1:8000/docs. The Vite `/api` proxy connects to port 8000. On macOS/Linux replace `.venv\Scripts\python.exe` with `.venv/bin/python`.

## Connect the real dataset

1. Open [Home Credit Default Risk on Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data). Sign in and accept the competition terms yourself.
2. Download `application_train.csv` into `dataset/raw/`. No supplementary tables are required for this implementation.
3. Validate and train from the project root:

```powershell
.\.venv\Scripts\python.exe -m dataset.validate_dataset
.\.venv\Scripts\python.exe -m ml.train --sample 20000
```

The optional sample is stratified with seed 42; remove `--sample` to use the full source. A full experiment includes five-fold CV, SVM probability estimation, nested stacking fits and randomized searches, so allow substantial computation time on a laptop. `--folds 3` reduces CV cost for development; record the change in your report. Do not describe a sampled experiment as a full-dataset experiment.

Restart the API after training and press **Refresh data** in the UI. The model is loaded once at startup. Use **New assessment** to make a real prediction. The form contains sensible starting values for editing; they are not records from the dataset.

Optional Kaggle CLI download: install `kaggle`, authenticate using its official instructions, accept the competition terms, then run `python -m dataset.download_dataset`. Never commit credentials.

## Model workflow

The notebook `notebooks/creditwise_final_project.ipynb` provides 33 documented sections. It calls the same implementation in `ml/train.py` as the CLI, preventing training/inference drift.

- Validate required columns, binary targets and applicant identifiers. Remove exact duplicate applicant records; reject conflicting records with the same ID.
- Use a reproducible 70/15/15 stratified train/validation/test split. EDA used for model development uses the training partition.
- Use 20 domain-selected raw features. This is an a priori feature schema, not a claim that data-driven feature selection has been completed.
- Engineer credit/income, annuity/income, goods/credit, age and employment features inside the saved pipeline. Treat the positive employment sentinel as missing.
- Fit imputation, scaling and unknown-safe one-hot encoding inside each pipeline and CV fold.
- Compare DummyClassifier, Logistic Regression, Decision Tree, KNN, SVM, Random Forest, AdaBoost, Gradient Boosting, soft Voting and Stacking. XGBoost is included only if separately installed.
- Tune Random Forest and Gradient Boosting with training-only randomized CV; select the highest validation average precision. Select a classification threshold on validation F1.
- Evaluate the selected, training-only fitted model once on the test partition. Retain that model instead of refitting after evaluation so deployed and reported probabilities match.
- Export the complete fitted estimator (including preprocessing), metadata, comparison/CV/evaluation JSON, diversity matrices, error analysis and figures. Reload and compare predictions numerically.

Stacking members each own preprocessing, including in inner CV. Post-tuning CV scores are descriptive and **not** nested unbiased estimates; the held-out test result is the final generalization estimate.

Optional SHAP: install a Python-compatible `shap` release, then run `python -m ml.explain`. This produces an approximate Kernel SHAP summary on validation rows. Permutation and tree importance require no optional dependency. The UI displays global permutation importance; it does not fabricate individual feature contributions.

## Reproducibility and verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd frontend
npm.cmd run build
```

`requirements-lock.txt` records the verified local Python environment. Use a matching Python version when restoring it. `frontend/package-lock.json` pins JavaScript dependencies. Test fixtures are intentionally synthetic and are written only to pytest temporary directories. They verify engineering behavior, not credit-risk performance.

After real training, run `python -m scripts.build_deliverables` to regenerate the report from saved results. The report remains explicitly incomplete while evaluation artifacts are absent. Open the notebook in Jupyter/VS Code and select the project virtual environment. Notebook outputs cannot be populated until the dataset is supplied.

## API

| Endpoint | Behavior |
| --- | --- |
| GET `/health` | API availability and whether a model is loaded |
| GET `/model-info` | Saved schema, version, threshold and training metadata; 503 if absent |
| GET `/metrics` | Saved evaluation artifacts; 404 if absent |
| GET `/dataset` | Validated dataset statistics; 404 if absent |
| POST `/predict` | Validated 20-feature input, real saved-model probabilities |
| POST `/batch-predict` | 1–100 applicants using the same pipeline |

Use Swagger's schema for request fields and types. Dates are represented as negative days, following the dataset. The UI converts years to negative days. Unknown occupation/education categories are safely encoded; ownership fields must be `Y` or `N`. Probabilities sum to one. Missing models return a descriptive 503; inputs return 422 on validation failure.

## Deployment preparation

`frontend/vercel.json` provides SPA rewrites. In Vercel select `frontend` as root, `npm run build`, output `dist`, and set `VITE_API_BASE_URL` to your deployed API URL. `render.yaml` defines the Python API. Set `FRONTEND_ORIGIN` to your exact frontend URL. Provide the trusted model and metadata in the backend environment before expecting predictions. Model artifacts are ignored by Git to avoid accidental dataset/model disclosure; upload via your chosen hosting artifact process. A missing artifact keeps the API healthy but inference unavailable.

Use project-relative defaults or environment variables `MODEL_PATH`, `METADATA_PATH`, `ARTIFACTS_DIR`, `FRONTEND_ORIGIN`. `.env.example` documents them; Python reads environment variables, so export them in your shell/host (a local `.env` is not loaded automatically). No live public deployment has been made. Never load untrusted joblib files: their format can execute code.

## Product details

Seven screens: overview, risk assessment/results, assessment history, model performance, explainable AI, dataset insights, and about. History supports ID search, risk filters, CSV export and confirmed clearing. Only result summaries are persisted in local storage; applicant data is not stored or logged. Storage is limited to the latest 100 results and is local to the current browser/device. The motion system respects `prefers-reduced-motion`.

## Interpretation and limitations

This is an academic CSE305/CA4 prototype, not an automated approval system. The target means recorded payment difficulties in the historical dataset. Probabilities are not calibrated credit scores. Fixed low/medium/high bands are illustrative, independent of the selected classification threshold. Importance is not causation. Dataset bias, subgroup fairness, probability calibration, distribution shift, security controls and monitoring require further study before real-world use. Project approval, faculty review, real-data notebook execution, experimental interpretation and live demonstration remain student responsibilities.

See `reports/final_project_report.md`, `reports/viva_preparation.md`, `reports/test_report.md`, and `reports/architecture.png`.
