"""Part D: release-gate smoke test for any ETA REST endpoint (Part A or Part C). Exit 0 = GO, 1 = NO-GO.

  python smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1 --max-p95-ms 80
"""
import argparse, math, sys, time
import numpy as np, requests

BASE = {"distance_km": 20.0, "n_stops": 5, "hour": 11, "weekday": 2, "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--expect-version", required=True)
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--customer-id", default="smoke-test")
    ap.add_argument("--n-latency", type=int, default=100)
    a = ap.parse_args()
    s = requests.Session()
    results = []

    def post(rows, headers=None):
        return s.post(a.url, json={"customer_id": a.customer_id, "instances": rows}, headers=headers or {}, timeout=10)

    def pred(**kw):
        r = post([{**BASE, **kw}]); r.raise_for_status(); return r.json()["predictions"][0]

    def check(name, fn):
        try:
            ok, ev = fn()
        except Exception as e:
            ok, ev = False, f"exception: {type(e).__name__}: {e}"
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {ev}")

    def c_valid():
        r = post([BASE]); j = r.json()
        p = j["predictions"][0]
        ok = r.status_code == 200 and isinstance(p, (int, float)) and math.isfinite(p) and 0 < p < 2000
        return ok, f"status={r.status_code}, prediction={p}"

    def c_version():
        v = post([BASE]).json().get("model_version")
        return v == a.expect_version, f"served={v!r}, expected={a.expect_version!r}"

    def c_batch():
        rows = [{**BASE, "distance_km": d} for d in (3, 80, 15, 140, 40)]
        batch = post(rows).json()["predictions"]
        singles = [pred(distance_km=d) for d in (3, 80, 15, 140, 40)]
        return len(batch) == 5 and np.allclose(batch, singles, atol=0.11), f"batch={batch} singles={singles}"

    def c_distance_monotone():
        ps = [pred(distance_km=d) for d in (2, 10, 30, 80, 150)]
        return all(b >= a_ for a_, b in zip(ps, ps[1:])), f"distance 2/10/30/80/150 km -> {ps}"

    def c_traffic_monotone():
        ps = [pred(traffic_index=t, distance_km=50) for t in (0.0, 0.5, 1.0)]
        return all(b >= a_ for a_, b in zip(ps, ps[1:])), f"traffic 0/0.5/1 @50 km -> {ps}"

    def c_invalid_422():
        codes = [post([{**BASE, "hour": 30}]).status_code,
                 post([{**BASE, "distance_km": 160, "n_stops": 25}]).status_code,
                 post([]).status_code]
        return all(c == 422 for c in codes), f"hour=30 / infeasible / empty batch -> {codes}"

    def c_latency():
        lat = []
        for _ in range(a.n_latency):
            t0 = time.perf_counter(); r = post([BASE]); lat.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
        p95 = float(np.percentile(lat, 95))
        return p95 <= a.max_p95_ms, f"p95={p95:.1f} ms over {a.n_latency} requests (limit {a.max_p95_ms})"

    check("1 valid request returns a finite positive ETA", c_valid)
    check("2 served model version matches", c_version)
    check("3 batch preserves order and matches single calls", c_batch)
    check("4 sanity: longer distance never gives a shorter ETA", c_distance_monotone)
    check("5 sanity: heavier traffic never shortens the ETA", c_traffic_monotone)
    check("6 invalid input is rejected with 422", c_invalid_422)
    check("7 single-row p95 latency within budget", c_latency)

    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} checks passed -> {'GO' if n_ok == len(results) else 'NO-GO'}")
    sys.exit(0 if n_ok == len(results) else 1)

if __name__ == "__main__":
    main()
