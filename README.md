# Module 4 Assignment 5: SwiftParcel ETA service

Roll no: DA24B020. Report: [REPORT.md](REPORT.md).

## Layout
| Folder | Files |
|---|---|
| root | `eta_data.py`, `load_test.py`, `requirements.txt` (given), `run_all.sh`, `REPORT.md` |
| `partA/` | `eta_app.py`, `test_eta_app.py`, `loadtest_results.json` |
| `partB/` | `eta_mlflow.py`, `test_gate.py`, `gate_output.txt`, `shadow_output.txt` |
| `partC/` | `eta_ray.py`, `verify_ray.py`, `verify_output.txt` |
| `partD/` | `smoke_eta.py` (abort criteria are in `REPORT.md`) |
| `results/` | every other log and table produced by `run_all.sh` |

Model files and the MLflow database are not committed; `eta_data.py` regenerates them.

## Run from a clean checkout (Linux, Python 3.10+, 2+ cores)
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    bash run_all.sh                      # about 5 minutes, runs Parts A-D

## Run one part by hand (from the repo root)
    source .venv/bin/activate
    export PYTHONPATH=$PWD:$PWD/partA:$PWD/partB:$PWD/partC:$PWD/partD
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python eta_data.py
    python -m pytest -q partA/test_eta_app.py partB/test_gate.py
    ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --port 8000          # Part A service
    python partB/eta_mlflow.py register && python partB/eta_mlflow.py gate  # Part B
    python partC/verify_ray.py                                             # Part C
    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
