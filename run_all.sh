#!/usr/bin/env bash
# Runs every part end to end from the repo root. Usage: bash run_all.sh (venv active)
set -u
cd "$(dirname "$0")"
ROOT=$PWD
export PYTHONPATH="$ROOT:$ROOT/partA:$ROOT/partB:$ROOT/partC:$ROOT/partD"
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
URL=http://127.0.0.1:8000/v1/models/eta:predict
mkdir -p results
cleanup() { pkill -f "uvicorn eta_app" 2>/dev/null; pkill -f "mlflow models serve" 2>/dev/null;
            pkill -f "scoring_server" 2>/dev/null; ray stop --force >/dev/null 2>&1; true; }
trap cleanup EXIT
wait_url() { for _ in $(seq 90); do curl -sf "$1" >/dev/null && return 0; sleep 1; done; echo "TIMEOUT $1"; return 1; }

echo "===== machine";  { echo "CPU cores: $(nproc)"; lscpu | grep -E "Model name|^CPU\(s\)"; free -h | head -2;
                         python --version; uname -sr; } | tee results/machine.txt

echo "===== data"; python eta_data.py | tee results/train_output.txt
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

echo "===== A2 tests"; python -m pytest -q partA/test_eta_app.py 2>&1 | tail -3 | tee results/A2_pytest.txt

echo "===== A3.1 load test (1 worker)"
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000 --log-level warning & wait_url http://127.0.0.1:8000/healthz
python load_test.py --url $URL --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 \
       --out partA/loadtest_results.json | tee results/A3_load_1worker.txt
echo "===== A3.3 batch 1 vs 100 at concurrency 1"
python load_test.py --url $URL --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 1   --out results/b1.json
python load_test.py --url $URL --data data/eta_sample.csv --concurrency 1 --duration 4 --batch 100 --out results/b100.json
python - <<'PY' | tee results/A3_batch.txt
import json
for b in (1, 100):
    r = json.load(open(f"results/b{b}.json"))[0]
    print(f"batch={b:3d}: {r['rps']} req/s, p50={r['p50_ms']} ms -> {1000/(r['rps']*b):.4f} ms/row (throughput), "
          f"{r['p50_ms']/b:.4f} ms/row (p50 latency / batch)")
PY
curl -s http://127.0.0.1:8000/metrics | head -20 > results/A_metrics_sample.txt
pkill -f "uvicorn eta_app"; sleep 2

echo "===== A3.4 change: 2 uvicorn workers"
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000 --workers 2 --log-level warning & wait_url http://127.0.0.1:8000/healthz
sleep 8
python load_test.py --url $URL --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 \
       --out results/loadtest_results_2workers.json | tee results/A3_load_2workers.txt
pkill -f "uvicorn eta_app"; sleep 2

echo "===== B1 register"; rm -rf mlflow.db mlruns mlartifacts
python partB/eta_mlflow.py register 2>/dev/null | tee results/B1_registry.txt
echo "===== B2 tests";   python -m pytest -q partB/test_gate.py 2>&1 | tail -3 | tee results/B2_pytest.txt
echo "===== B2 gate"
{ echo "### defaults"; python partB/eta_mlflow.py gate 2>/dev/null;
  echo; echo "### min_rel_gain=0.60"; python partB/eta_mlflow.py gate --min-rel-gain 0.60 2>/dev/null; } | tee partB/gate_output.txt

echo "===== B3 shadow"
mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local > results/serve_prod.log 2>&1 &
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local > results/serve_cand.log 2>&1 &
wait_url http://127.0.0.1:5101/ping && wait_url http://127.0.0.1:5102/ping
python partB/eta_mlflow.py shadow 2>/dev/null | tee partB/shadow_output.txt
echo "===== B3 evidence: move alias prod->v2 while the 5101 server is running"
python - <<'PY' | tee results/B3_alias_move.txt
import requests, eta_mlflow as em
from mlflow import MlflowClient
c = MlflowClient(tracking_uri=em.TRACKING_URI)
row = {"distance_km": 20, "n_stops": 5, "hour": 11, "weekday": 2, "traffic_index": 0.3, "rain": 0, "weight_kg": 5}
ask = lambda: requests.post("http://127.0.0.1:5101/invocations", json={"dataframe_records": [row]}).json()["predictions"][0]
print("before move :", ask())
v2 = c.get_model_version_by_alias("eta-model", "candidate").version
v1 = c.get_model_version_by_alias("eta-model", "prod").version
c.set_registered_model_alias("eta-model", "prod", v2)
print(f"alias prod now -> version {c.get_model_version_by_alias('eta-model','prod').version}")
print("after move  :", ask())
c.set_registered_model_alias("eta-model", "prod", v1)
print(f"alias prod restored -> version {v1}")
PY
pkill -f "mlflow models serve"; pkill -f scoring_server; sleep 2

echo "===== C2 verify"; ray stop --force >/dev/null 2>&1
python partC/verify_ray.py 2>/dev/null | tee partC/verify_output.txt
ray stop --force >/dev/null 2>&1

echo "===== D1 smoke against Part A (v1 expected -> GO; v2 expected -> NO-GO)"
ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000 --log-level warning & wait_url http://127.0.0.1:8000/healthz
{ python partD/smoke_eta.py --url $URL --expect-version v1 --max-p95-ms 80; echo "exit code: $?";
  echo; python partD/smoke_eta.py --url $URL --expect-version v2 --max-p95-ms 80; echo "exit code: $?"; } | tee results/D1_smoke.txt
pkill -f "uvicorn eta_app"; sleep 2

echo "===== D1 smoke against the Ray router (Part C, weight 0.1, customer in the v1 bucket)"
python - <<'PY' 2>/dev/null | grep -E '^\[(PASS|FAIL)\]|checks passed|exit code' | tee results/D1_smoke_ray.txt
import subprocess, sys, ray
from ray import serve
from eta_ray import build
ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
serve.start(http_options={"host": "127.0.0.1", "port": 8000})
serve.run(build(weight=0.1), name="eta", route_prefix="/")
rc = subprocess.call([sys.executable, "partD/smoke_eta.py", "--url", "http://127.0.0.1:8000/v1/models/eta:predict",
                      "--expect-version", "v1", "--customer-id", "cust-00000"])
print("exit code:", rc, flush=True)
serve.shutdown(); ray.shutdown()
PY

echo; echo "ALL DONE -- outputs in results/ and partA..partD"
