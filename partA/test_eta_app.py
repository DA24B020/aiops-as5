"""Part A2 tests. Run: pytest -q test_eta_app.py"""
import re, uuid
import pytest
from fastapi.testclient import TestClient
import eta_app

client = TestClient(eta_app.app, raise_server_exceptions=False)
URL = "/v1/models/eta:predict"

def row(**kw):
    r = dict(distance_km=12.5, n_stops=4, hour=10, weekday=2, traffic_index=0.3, rain=0, weight_kg=5.0)
    r.update(kw)
    return r

def fields(resp):
    return [d["field"] for d in resp.json()["details"]]

def test_valid_request():
    r = client.post(URL, json={"instances": [row()]})
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"predictions", "model_version", "request_id"}
    assert len(j["predictions"]) == 1 and isinstance(j["predictions"][0], float)
    assert j["predictions"][0] == round(j["predictions"][0], 1)
    assert j["model_version"] == eta_app.MODEL_VERSION

def test_batch_order_preserved():
    rows = [row(distance_km=d) for d in (2, 150, 40, 1, 90)]
    batch = client.post(URL, json={"instances": rows}).json()["predictions"]
    singles = [client.post(URL, json={"instances": [r]}).json()["predictions"][0] for r in rows]
    assert batch == singles
    assert batch[1] > batch[3]

def test_out_of_range_value():
    r = client.post(URL, json={"instances": [row(hour=24)]})
    assert r.status_code == 422
    j = r.json()
    assert j["error"] == "validation_failed" and "request_id" in j
    assert any("hour" in f for f in fields(r))

def test_missing_field():
    bad = row(); del bad["traffic_index"]
    r = client.post(URL, json={"instances": [bad]})
    assert r.status_code == 422 and any("traffic_index" in f for f in fields(r))

def test_wrong_type():
    r = client.post(URL, json={"instances": [row(n_stops="many")]})
    assert r.status_code == 422 and any("n_stops" in f for f in fields(r))

def test_rain_must_be_binary():
    r = client.post(URL, json={"instances": [row(rain=2)]})
    assert r.status_code == 422 and any("rain" in f for f in fields(r))

def test_weight_zero_rejected():
    r = client.post(URL, json={"instances": [row(weight_kg=0)]})
    assert r.status_code == 422 and any("weight_kg" in f for f in fields(r))

def test_cross_field_infeasible():
    r = client.post(URL, json={"instances": [row(distance_km=151, n_stops=21)]})
    assert r.status_code == 422
    assert "infeasible" in r.text

@pytest.mark.parametrize("d,s", [(150, 21), (151, 20)])
def test_cross_field_boundary_is_feasible(d, s):
    assert client.post(URL, json={"instances": [row(distance_km=d, n_stops=s)]}).status_code == 200

def test_batch_empty_rejected():
    r = client.post(URL, json={"instances": []})
    assert r.status_code == 422 and any("instances" in f for f in fields(r))

def test_batch_500_ok_501_rejected():
    assert client.post(URL, json={"instances": [row()] * 500}).status_code == 200
    r = client.post(URL, json={"instances": [row()] * 501})
    assert r.status_code == 422 and any("instances" in f for f in fields(r))

def test_request_id_echoed():
    r = client.post(URL, json={"instances": [row()]}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123" and r.json()["request_id"] == "abc-123"

def test_request_id_generated():
    r = client.post(URL, json={"instances": [row()]})
    rid = r.headers["X-Request-ID"]
    uuid.UUID(rid)
    assert r.json()["request_id"] == rid

def test_request_id_on_error():
    r = client.post(URL, json={"instances": [row(hour=-1)]}, headers={"X-Request-ID": "err-1"})
    assert r.status_code == 422
    assert r.headers["X-Request-ID"] == "err-1" and r.json()["request_id"] == "err-1"
    r2 = client.post(URL, json={"instances": []})
    assert r2.json()["request_id"] == r2.headers["X-Request-ID"]

def _counter(text, path, status):
    m = re.search(rf'eta_requests_total\{{path="{re.escape(path)}",status="{status}"\}} (\d+)', text)
    return int(m.group(1)) if m else 0

def test_metrics_output():
    before = client.get("/metrics").text
    client.post(URL, json={"instances": [row()]})
    client.post(URL, json={"instances": [row(hour=99)]})
    text = client.get("/metrics").text
    assert _counter(text, URL, 200) == _counter(before, URL, 200) + 1
    assert _counter(text, URL, 422) == _counter(before, URL, 422) + 1
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert len(re.findall(r"eta_request_latency_seconds_bucket\{le=", text)) >= 5
    assert "eta_request_latency_seconds_sum" in text and "eta_request_latency_seconds_count" in text
    assert 'path="/metrics"' not in text

def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}

def test_generic_500(monkeypatch):
    class Boom:
        def predict(self, X):
            raise RuntimeError("secret-internal-detail /opt/model.bin")
    monkeypatch.setattr(eta_app, "model", Boom())
    r = client.post(URL, json={"instances": [row()]}, headers={"X-Request-ID": "boom"})
    assert r.status_code == 500
    assert "secret" not in r.text and "Traceback" not in r.text and "RuntimeError" not in r.text
    assert r.json() == {"error": "internal_error", "request_id": "boom"}
    assert r.headers["X-Request-ID"] == "boom"
