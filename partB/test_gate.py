"""Part B2 tests of the pure decide() function. Run: pytest -q test_gate.py"""
import pytest
from eta_mlflow import decide

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 3.0}

def cand(**kw):
    c = {"mae": 9.0, "mae_rush": 11.0, "mae_rain": 10.0, "p95_ms": 4.0}
    c.update(kw)
    return c

def test_clear_win_promotes():
    out = decide(PROD, cand())
    assert out["promote"] is True
    assert set(out["criteria"]) == {"mae_gain", "latency_p95", "slice_mae_rush", "slice_mae_rain"}
    assert all(c["pass"] for c in out["criteria"].values())

def test_mae_gain_just_inside_threshold():
    assert decide(PROD, cand(mae=9.69))["promote"] is True

def test_mae_gain_just_outside_threshold():
    out = decide(PROD, cand(mae=9.71))
    assert out["promote"] is False and out["criteria"]["mae_gain"]["pass"] is False

def test_mae_gain_exactly_at_threshold_passes():
    assert decide({**PROD, "mae": 8.0}, cand(mae=7.0), min_rel_gain=0.125)["criteria"]["mae_gain"]["pass"]

def test_worse_mae_never_promotes():
    assert decide(PROD, cand(mae=10.5))["promote"] is False

@pytest.mark.parametrize("p95,ok", [(9.99, True), (10.0, True), (10.01, False)])
def test_latency_boundary(p95, ok):
    out = decide(PROD, cand(p95_ms=p95))
    assert out["criteria"]["latency_p95"]["pass"] is ok and out["promote"] is ok

@pytest.mark.parametrize("rush,ok", [(12.59, True), (12.61, False)])
def test_rush_slice_boundary(rush, ok):
    out = decide(PROD, cand(mae_rush=rush))
    assert out["criteria"]["slice_mae_rush"]["pass"] is ok and out["promote"] is ok

@pytest.mark.parametrize("rain,ok", [(11.54, True), (11.56, False)])
def test_rain_slice_boundary(rain, ok):
    out = decide(PROD, cand(mae_rain=rain))
    assert out["criteria"]["slice_mae_rain"]["pass"] is ok and out["promote"] is ok

def test_overall_win_but_slice_regression_blocks():
    out = decide(PROD, cand(mae=5.0, mae_rain=13.0))
    assert out["criteria"]["mae_gain"]["pass"] and not out["criteria"]["slice_mae_rain"]["pass"]
    assert out["promote"] is False

def test_custom_thresholds_respected():
    assert decide(PROD, cand(), min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=50), max_p95_ms=100)["promote"] is True

def test_is_pure():
    p, c = dict(PROD), cand()
    decide(p, c); decide(p, c)
    assert p == PROD and c == cand()
