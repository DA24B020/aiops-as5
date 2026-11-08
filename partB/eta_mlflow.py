"""Part B: MLflow registry, promotion gate, shadow comparison. Pyfunc + alias pattern adapted from the Module 4 lecture notebook.

  python eta_mlflow.py register | gate [--min-rel-gain 0.60] | shadow | table
"""
import argparse, json, os, time
import joblib, requests
import numpy as np, pandas as pd
import mlflow, mlflow.pyfunc
from mlflow import MlflowClient
from mlflow.models import infer_signature

import eta_data

MODEL_NAME = "eta-model"
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]

def _pin(pkg):
    from importlib.metadata import version
    return f"{pkg}=={version(pkg)}"

class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a joblib bundle {model, feature_columns, version}; returns eta_minutes + model_version."""
    def load_context(self, context):
        b = joblib.load(context.artifacts["bundle"])
        self.model, self.features, self.version = b["model"], list(b["feature_columns"]), b["version"]

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.features]
        y = np.round(self.model.predict(X).astype(float), 1)
        return pd.DataFrame({"eta_minutes": y, "model_version": [self.version] * len(y)})

def register(data_dir="data"):
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("swiftparcel-eta")
    train = pd.read_csv(f"{data_dir}/eta_train.csv")
    X = train[eta_data.FEATURES].head(50)
    reqs = [_pin(p) for p in ("mlflow", "scikit-learn", "pandas", "numpy", "joblib")]
    client = MlflowClient()
    versions = {}
    for v in ("v1", "v2"):
        path = f"{data_dir}/eta_{v}.joblib"
        b = joblib.load(path)
        out = pd.DataFrame({"eta_minutes": np.round(b["model"].predict(X).astype(float), 1),
                            "model_version": [v] * len(X)})
        with mlflow.start_run(run_name=f"eta-{v}"):
            mlflow.log_params({"bundle_version": v, "estimator": type(b["model"]).__name__})
            info = mlflow.pyfunc.log_model(
                name="model", python_model=EtaPyfunc(), artifacts={"bundle": path},
                signature=infer_signature(X, out), input_example=X.head(3),
                pip_requirements=reqs, code_paths=[eta_data.__file__, os.path.abspath(__file__)],
                registered_model_name=MODEL_NAME)
            versions[v] = info.registered_model_version
    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])
    table = registry_table()
    print(table.to_string(index=False))
    return table

def registry_table():
    client = MlflowClient(tracking_uri=TRACKING_URI)
    rows = []
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        mv = client.get_model_version(MODEL_NAME, mv.version)
        rows.append({"name": MODEL_NAME, "version": int(mv.version), "aliases": ",".join(mv.aliases) or "-",
                     "run_id": mv.run_id[:8]})
    return pd.DataFrame(rows).sort_values("version")

def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure function. prod/cand: dicts with mae, mae_rush, mae_rain, p95_ms.
    Slice regression is RELATIVE: cand_slice <= prod_slice * (1 + max_slice_regression)."""
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"]
    crit = {
        "mae_gain": {"value": round(rel_gain, 4), "threshold": min_rel_gain, "pass": rel_gain >= min_rel_gain},
        "latency_p95": {"value": round(cand["p95_ms"], 3), "threshold": max_p95_ms, "pass": cand["p95_ms"] <= max_p95_ms},
    }
    for s in ("mae_rush", "mae_rain"):
        reg = (cand[s] - prod[s]) / prod[s]
        crit[f"slice_{s}"] = {"value": round(reg, 4), "threshold": max_slice_regression,
                              "pass": reg <= max_slice_regression}
    return {"criteria": crit, "promote": all(c["pass"] for c in crit.values())}

def _evaluate(m, fresh, n_latency=200):
    y = fresh["eta_minutes"].to_numpy()
    pred = m.predict(fresh[eta_data.FEATURES])["eta_minutes"].to_numpy()
    err = np.abs(pred - y)
    rush = fresh["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (fresh["rain"] == 1).to_numpy()
    X = fresh[eta_data.FEATURES]
    lat = []
    for i in range(n_latency):
        row = X.iloc[[i]]
        t0 = time.perf_counter(); m.predict(row); lat.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()), "mae_rain": float(err[rain].mean()),
            "p95_ms": float(np.percentile(lat, 95))}

def promotion_gate(**thresholds):
    mlflow.set_tracking_uri(TRACKING_URI)
    fresh = eta_data.make_data(2000, seed=99)
    prod = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
    cand = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate")
    for m in (prod, cand):
        m.predict(fresh[eta_data.FEATURES].head(5))
    pm, cm = _evaluate(prod, fresh), _evaluate(cand, fresh)
    out = decide(pm, cm, **thresholds)
    out["prod_metrics"] = {k: round(v, 3) for k, v in pm.items()}
    out["candidate_metrics"] = {k: round(v, 3) for k, v in cm.items()}
    out["thresholds"] = thresholds
    return out

def shadow(prod_url="http://127.0.0.1:5101/invocations", cand_url="http://127.0.0.1:5102/invocations",
           n=200, data="data/eta_fresh.csv"):
    rows = pd.read_csv(data)[eta_data.FEATURES].head(n).to_dict(orient="records")
    s = requests.Session()
    res = {"prod": {"pred": [], "lat": [], "ver": set()}, "cand": {"pred": [], "lat": [], "ver": set()}}
    for i, r in enumerate(rows):
        order = [("prod", prod_url), ("cand", cand_url)]
        if i % 2: order.reverse()
        for k, url in order:
            t0 = time.perf_counter()
            resp = s.post(url, json={"dataframe_records": [r]}, timeout=30)
            res[k]["lat"].append((time.perf_counter() - t0) * 1000)
            resp.raise_for_status()
            p = resp.json()["predictions"][0]
            res[k]["pred"].append(p["eta_minutes"]); res[k]["ver"].add(p["model_version"])
    a, b = np.array(res["prod"]["pred"]), np.array(res["cand"]["pred"])
    d = np.abs(a - b)
    y = pd.read_csv(data)["eta_minutes"].head(n).to_numpy()
    out = {"n_requests": n,
           "mean_abs_diff_min": round(float(d.mean()), 2),
           "pct_diff_gt_10min": round(float((d > 10).mean() * 100), 1),
           "prod_p95_ms": round(float(np.percentile(res["prod"]["lat"], 95)), 2),
           "cand_p95_ms": round(float(np.percentile(res["cand"]["lat"], 95)), 2),
           "prod_versions": sorted(res["prod"]["ver"]), "cand_versions": sorted(res["cand"]["ver"]),
           "prod_mae_on_these_200": round(float(np.abs(a - y).mean()), 2),
           "cand_mae_on_these_200": round(float(np.abs(b - y).mean()), 2)}
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "table", "gate", "shadow"])
    ap.add_argument("--min-rel-gain", type=float); ap.add_argument("--max-p95-ms", type=float)
    ap.add_argument("--max-slice-regression", type=float)
    a = ap.parse_args()
    if a.cmd == "register": register()
    elif a.cmd == "table": print(registry_table().to_string(index=False))
    elif a.cmd == "gate":
        th = {k: v for k, v in dict(min_rel_gain=a.min_rel_gain, max_p95_ms=a.max_p95_ms,
                                    max_slice_regression=a.max_slice_regression).items() if v is not None}
        print(json.dumps(promotion_gate(**th), indent=2))
    elif a.cmd == "shadow": print(json.dumps(shadow(), indent=2))
