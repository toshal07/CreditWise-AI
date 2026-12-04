# Verification report

Verified on 3 December 2026 using Windows, Node 24.19.0 and Python 3.14. Exact installed Python dependencies are in requirements-lock.txt.

| Check | Actual result |
| --- | --- |
| Frontend TypeScript + Vite production build | Passed; separate app, charts, motion and vendor chunks |
| `python -m pytest -q` | 26 passed in 34.64 seconds |
| Dataset-missing behavior | Validator exited with clear Kaggle download instructions; expected failure |
| Notebook code validation | All 33 executable cells compile |
| Desktop UI | Dashboard and three-step assessment form visually inspected |
| Mobile UI | 390 × 844 viewport; dashboard, navigation and history filter inspected; no horizontal page overflow |
| Live local API connection | Dashboard displayed API connected / Model not trained |
| Architecture graphic | Rendered and visually inspected |

## Automated coverage

- Real fitted pipeline construction and reload using **synthetic test-only fixtures**.
- Complete experiment orchestration, randomized tuning, CV, ensemble fitting, evaluation export and at least 17 figures, isolated inside pytest temporary storage.
- All ten model types fit and produce finite two-class probabilities.
- Probability bounds, sums and threshold-based labels.
- API health, missing model, model metadata, malformed metrics and unknown categories.
- Required fields, malformed JSON, numerical bounds, inconsistent household/employment fields and ownership enums.
- Batch limits and restricted CORS behavior.
- Safe financial ratios, employment sentinel treatment, dataset validation, duplicate detection and disjoint splits.

## Browser checks

The local preview renders the dashboard with its orbital graphic, setup cards and real API status. Navigation opens the assessment flow, all three steps advance, and final submission is disabled when the production model is absent. Mobile navigation opens/closes and the history risk filter changes correctly. A discovered ownership dropdown mismatch was corrected so Yes/No display labels submit the required Y/N values.

## Remaining verification limits

No real dataset was supplied. Consequently, the research notebook has not been executed on Home Credit, no production joblib has been trained, no genuine credit-risk metric has been measured, and no real-data frontend-to-model prediction has been demonstrated. Populated history export/clearing and populated chart pages were not exercised in the browser. SHAP and a live public deployment were not executed. No synthetic fixture results were copied into the application's production artifacts.

The test run emits upstream deprecation notices for Starlette/httpx integration, SVC probability estimation, and Seaborn/Matplotlib compatibility. They did not cause test failures; lockfiles capture the tested versions.
