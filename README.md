# Public Bus Passenger Demand Estimation – MLOps

Predicts passengers for the next scheduled bus trip. Full lifecycle: data versioning → feature store → MLflow models → Prefect → GitHub Actions → FastAPI.

| Folder | What's inside |
|---|---|
| `data/` | `bus_demand_v1.csv` (250 routine), `bus_demand_v2.csv` (V1 + 100 festival), `holdout_test.csv` (80 reserved: 50 routine + 30 festival), `data_versions.json` |
| `features/` | Stored engineered features `features_v1.csv`, `features_v2.csv` (reused by training) |
| `src/` | `data_gen.py`, `features.py` (shared preprocessing), `pipeline.py` (Prefect flow + MLflow) |
| `models/` | `baseline_v1.joblib`, `production_model.joblib`, `model_comparison.json` |
| `app/main.py` | FastAPI `/health`, `/predict` |
| `tests/` | pytest: prediction + input validation |
| `.github/workflows/ci.yml` | GitHub Actions CI |
| `mlflow.db` | MLflow tracking + model registry (versions 1 and 2, alias `production`) |
| `report/MLOps_Report.pdf` | Final report |

Run: `python src/pipeline.py` → `uvicorn app.main:app` → `curl localhost:8000/health`
