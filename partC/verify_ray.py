"""Part C2: deploy eta_ray on a 2-CPU Ray and verify the sticky canary. Run: python verify_ray.py | tee verify_output.txt"""
import time
import ray, requests
from ray import serve
from eta_ray import build, bucket, CANDIDATE_AUTOSCALING

URL = "http://127.0.0.1:8000/v1/models/eta:predict"
ROW = {"distance_km": 12.5, "n_stops": 4, "hour": 10, "weekday": 2, "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}
IDS = [f"cust-{i:05d}" for i in range(1000)]
S = requests.Session()

def call(cid, beta=False):
    h = {"X-Beta": "1"} if beta else {}
    r = S.post(URL, json={"customer_id": cid, "instances": [ROW]}, headers=h, timeout=30)
    r.raise_for_status()
    return r.json()["arm"]

def arms(ids):
    return {c: call(c) for c in ids}

def deploy(weight):
    t0 = time.time()
    serve.run(build(weight=weight), name="eta", route_prefix="/")
    for _ in range(60):
        try:
            if S.get("http://127.0.0.1:8000/healthz", timeout=5).json().get("weight") == weight: break
        except Exception: pass
        time.sleep(1)
    print(f"  deployed weight={weight} in {time.time()-t0:.1f}s")

def check(name, cond, evidence):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}: {evidence}")
    assert cond, name

ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
serve.start(http_options={"host": "127.0.0.1", "port": 8000})
print(f"Ray resources: {ray.cluster_resources().get('CPU')} CPUs")
print(f"Candidate autoscaling_config: {CANDIDATE_AUTOSCALING}")

deploy(0.2)
st = serve.status().applications["eta"]
print("  deployments:", {d: (s.status.value if hasattr(s.status, 'value') else str(s.status))
                         for d, s in st.deployments.items()})
first = arms(IDS)
share = sum(a == "v2" for a in first.values()) / len(IDS)
check("(a) candidate share within 0.20 +/- 0.04", abs(share - 0.2) <= 0.04,
      f"{sum(a=='v2' for a in first.values())}/1000 = {share:.3f}")

sample = IDS[:200]
second = arms(sample)
flips = [c for c in sample if second[c] != first[c]]
check("(b) 200 customers keep their arm on a 2nd call", not flips,
      f"flips={len(flips)}, v2 among sample={sum(second[c]=='v2' for c in sample)}")

deploy(0.2)
third = arms(sample)
flips = [c for c in sample if third[c] != first[c]]
check("(c) same arms after identical redeploy", not flips, f"flips={len(flips)}")

deploy(0.5)
after = arms(IDS)
back = [c for c in IDS if first[c] == "v2" and after[c] == "v1"]
moved_up = sum(first[c] == "v1" and after[c] == "v2" for c in IDS)
share5 = sum(a == "v2" for a in after.values()) / len(IDS)
check("(d) no v2 customer moved back to v1 after 0.2->0.5", not back,
      f"moved back={len(back)}, newly moved to v2={moved_up}, new share={share5:.3f}")

prod_customers = [c for c in IDS if after[c] == "v1"][:50]
forced = [call(c, beta=True) for c in prod_customers]
check("(e) X-Beta: 1 forces v2 for 50 prod-bucket customers", all(a == "v2" for a in forced),
      f"{sum(a=='v2' for a in forced)}/50 v2; same ids without header -> "
      f"{sum(call(c)=='v1' for c in prod_customers[:10])}/10 still v1")

print("\nbucket() example:", {c: round(bucket(c), 4) for c in IDS[:3]})
print("ALL CHECKS PASSED")
serve.shutdown(); ray.shutdown()
