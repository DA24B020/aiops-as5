"""Part A: SwiftParcel ETA REST service. Middleware and metrics pattern adapted from the Module 4 lecture notebook."""
import os, time, uuid, threading
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

MODEL_PATH = os.environ.get("ETA_MODEL", "data/eta_v1.joblib")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = list(bundle["feature_columns"])
MODEL_VERSION = bundle["version"]

class Delivery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: Literal[0, 1]
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self

class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=500)

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
_lock = threading.Lock()
_req_total = {}
_hist = {"buckets": [0] * len(BUCKETS), "sum": 0.0, "count": 0}
KNOWN_PATHS = {"/v1/models/eta:predict", "/healthz"}

def _observe(path, status, seconds):
    with _lock:
        _req_total[(path, status)] = _req_total.get((path, status), 0) + 1
        for i, le in enumerate(BUCKETS):
            if seconds <= le:
                _hist["buckets"][i] += 1
        _hist["sum"] += seconds
        _hist["count"] += 1

def _render_metrics():
    with _lock:
        lines = ["# HELP eta_requests_total Total HTTP requests.", "# TYPE eta_requests_total counter"]
        for (p, s), c in sorted(_req_total.items()):
            lines.append(f'eta_requests_total{{path="{p}",status="{s}"}} {c}')
        lines += ["# HELP eta_request_latency_seconds Request latency in seconds.",
                  "# TYPE eta_request_latency_seconds histogram"]
        for le, c in zip(BUCKETS, _hist["buckets"]):
            lines.append(f'eta_request_latency_seconds_bucket{{le="{le}"}} {c}')
        lines.append(f'eta_request_latency_seconds_bucket{{le="+Inf"}} {_hist["count"]}')
        lines.append(f'eta_request_latency_seconds_sum {_hist["sum"]:.6f}')
        lines.append(f'eta_request_latency_seconds_count {_hist["count"]}')
    return "\n".join(lines) + "\n"

app = FastAPI(title="SwiftParcel ETA", version=str(MODEL_VERSION))

@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("x-request-id") or str(uuid.uuid4())
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        response = JSONResponse({"error": "internal_error", "request_id": rid}, status_code=500)
    response.headers["X-Request-ID"] = rid
    path = request.url.path
    if path != "/metrics":
        _observe(path if path in KNOWN_PATHS else "other", response.status_code, time.perf_counter() - t0)
    return response

def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())

@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    details = []
    for e in exc.errors():
        loc = [str(x) for x in e.get("loc", []) if x != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": e.get("msg", "invalid")})
    return JSONResponse(status_code=422,
                        content={"error": "validation_failed", "details": details, "request_id": _rid(request)})

@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    rid = _rid(request)
    try:
        X = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURES]
        preds = [round(float(p), 1) for p in model.predict(X)]
    except Exception:
        return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})
    return {"predictions": preds, "model_version": MODEL_VERSION, "request_id": rid}

@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}

@app.get("/metrics")
def metrics():
    return PlainTextResponse(_render_metrics(), media_type="text/plain; version=0.0.4")
