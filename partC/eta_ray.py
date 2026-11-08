"""Part C: Ray Serve sticky canary. Prod v1 (2 replicas), candidate v2 (autoscaled 1-3).
Deployment/handle pattern adapted from the Module 4 lecture notebook."""
import hashlib, os, time
from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ray import serve

DATA_DIR = os.environ.get("ETA_DATA_DIR", "data")

ROUTER_CPUS, MODEL_CPUS = 0.2, 0.3
CANDIDATE_AUTOSCALING = {
    "min_replicas": 1, "initial_replicas": 1, "max_replicas": 3,
    "target_ongoing_requests": 2,
    "upscale_delay_s": 5, "downscale_delay_s": 30,
    "metrics_interval_s": 2, "look_back_period_s": 10,
}

def bucket(customer_id: str) -> float:
    """Stable, process-independent hash of the id mapped to [0, 1)."""
    h = hashlib.sha256(customer_id.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64

def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    return "v2" if beta or bucket(customer_id) < weight else "v1"

@serve.deployment(ray_actor_options={"num_cpus": MODEL_CPUS})
class EtaModel:
    def __init__(self, bundle_path: str, extra_work_ms: float = 0.0):
        import joblib
        b = joblib.load(bundle_path)
        self.model, self.features, self.version = b["model"], list(b["feature_columns"]), b["version"]
        self.extra_work_ms = extra_work_ms
        try:
            self.replica = serve.get_replica_context().replica_id.unique_id
        except Exception:
            self.replica = f"pid-{os.getpid()}"

    def predict(self, rows: List[dict]) -> dict:
        X = pd.DataFrame(rows)[self.features]
        y = [round(float(v), 1) for v in self.model.predict(X)]
        if self.extra_work_ms > 0:
            end = time.perf_counter() + self.extra_work_ms / 1000
            while time.perf_counter() < end:
                pass
        return {"predictions": y, "model_version": self.version, "served_by": self.replica}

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

class RoutedRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    instances: List[Delivery] = Field(min_length=1, max_length=500)

api = FastAPI(title="SwiftParcel ETA canary")

@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": ROUTER_CPUS})
@serve.ingress(api)
class Router:
    def __init__(self, prod, cand, weight: float = 0.1):
        self.handles = {"v1": prod, "v2": cand}
        self.weight = float(weight)

    @api.post("/v1/models/eta:predict")
    async def predict(self, req: RoutedRequest, x_beta: Optional[str] = Header(default=None)):
        arm = choose_arm(req.customer_id, self.weight, beta=(x_beta == "1"))
        out = await self.handles[arm].predict.remote([d.model_dump() for d in req.instances])
        return {**out, "arm": arm, "customer_id": req.customer_id}

    @api.get("/healthz")
    def healthz(self):
        return {"status": "ok", "weight": self.weight}

def build(weight: float = 0.1, extra_work_ms: float = 0.0):
    prod = EtaModel.options(name="EtaProd", num_replicas=2).bind(
        os.path.abspath(os.path.join(DATA_DIR, "eta_v1.joblib")), extra_work_ms)
    cand = EtaModel.options(name="EtaCandidate",
                            autoscaling_config=CANDIDATE_AUTOSCALING).bind(
        os.path.abspath(os.path.join(DATA_DIR, "eta_v2.joblib")), extra_work_ms)
    return Router.bind(prod, cand, weight)

app = build()
