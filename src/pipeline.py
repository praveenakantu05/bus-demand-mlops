"""Tasks 2-4: Prefect flow -> data gen, features, train, evaluate, register in MLflow."""
import json, os, sys, joblib, numpy as np, pandas as pd, mlflow
from prefect import flow, task
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
sys.path.insert(0, os.path.dirname(__file__))
from data_gen import main as gen_data
from features import build_feature_store, build_preprocessor, engineer, CAT, NUM

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("bus_demand")
NAME = "bus_demand_model"

def metrics(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "R2": round(r2_score(y, p), 3)}

@task
def generate():
    gen_data("data")

@task
def make_features():
    build_feature_store("data/bus_demand_v1.csv", "features/features_v1.csv")
    build_feature_store("data/bus_demand_v2.csv", "features/features_v2.csv")

@task
def train(version, model, params):
    df = pd.read_csv(f"features/features_{version}.csv")       # REUSE stored features
    X, y = df[NUM + CAT], df["passengers"]
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([("prep", build_preprocessor()), ("model", model.set_params(**params))])
    pipe.fit(Xtr, ytr)
    return pipe, metrics(yva, pipe.predict(Xva))

@task
def evaluate_holdout(pipe):
    ho = engineer(pd.read_csv("data/holdout_test.csv"))
    out = {"overall": metrics(ho["passengers"], pipe.predict(ho[NUM + CAT]))}
    for name, g in ho.groupby("is_festival"):
        out["festival" if name else "routine"] = metrics(g["passengers"], pipe.predict(g[NUM + CAT]))
    return out

@task
def register(pipe, run_name, params, val, ho, data_version):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**params, "data_version": data_version})
        mlflow.log_metrics({f"val_{k}": v for k, v in val.items()})
        for cond, m in ho.items():
            mlflow.log_metrics({f"holdout_{cond}_{k}": v for k, v in m.items()})
        info = mlflow.sklearn.log_model(pipe, name="model", registered_model_name=NAME,
                                         serialization_format="cloudpickle")
    return info

@flow(name="bus-demand-mlops")
def run():
    os.makedirs("models", exist_ok=True); os.makedirs("features", exist_ok=True)
    generate(); make_features()
    results = {}
    # Baseline: Linear Regression on V1 (simple, interpretable)
    p1, v1 = train("v1", LinearRegression(), {})
    results["v1_LinearRegression"] = {"pipe": p1, "val": v1, "params": {}}
    # V2: candidates tuned on VALIDATION only (LinearRegression + RandomForest grid)
    cands = [("LinearRegression", LinearRegression(), {})]
    for ne in [100, 200]:
        for md in [6, 10, None]:
            cands.append(("RandomForest", RandomForestRegressor(), {"n_estimators": ne, "max_depth": md, "random_state": 42}))
    tuning, best = [], None
    for nm, mdl, prm in cands:
        p, v = train("v2", mdl, prm)
        tuning.append({"model": nm, "params": str(prm), **v}); print(nm, prm, v)
        if best is None or v["MAE"] < best[1]["MAE"]:
            best = (p, v, prm, nm)
    results["v2_" + best[3]] = {"pipe": best[0], "val": best[1], "params": best[2]}
    # Baseline V1 on the festival rows of the V2 validation split (unseen by V1)
    df2 = pd.read_csv("features/features_v2.csv")
    _, va2 = train_test_split(df2, test_size=0.2, random_state=42)
    fv = va2[va2.is_festival == 1]
    base_on_fest = metrics(fv["passengers"], p1.predict(fv[NUM + CAT]))
    # Holdout (reporting only - no tuning on it) + MLflow registry
    report = {}
    for i, (k, r) in enumerate(results.items(), 1):
        ho = evaluate_holdout(r["pipe"])
        register(r["pipe"], k, {kk: str(vv) for kk, vv in r["params"].items()}, r["val"], ho, k[:2])
        report[k] = {"registry_version": i, "params": r["params"], "validation": r["val"], "holdout": ho}
    # Production = V2 model: best validation MAE among V2 candidates; V1 baseline fails on festival validation rows
    prod = "v2_" + best[3]
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(NAME, "production", report[prod]["registry_version"])
    joblib.dump(results[prod]["pipe"], "models/production_model.joblib")
    joblib.dump(p1, "models/baseline_v1.joblib")
    report["production_model"] = prod
    report["v2_tuning_validation"] = tuning
    report["baseline_v1_on_v2_festival_validation"] = base_on_fest
    json.dump(report, open("models/model_comparison.json", "w"), indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))

if __name__ == "__main__":
    run()
