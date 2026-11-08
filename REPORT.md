# Module 4 Assignment: SwiftParcel ETA service (Report)
Name / Roll no: Raghav Iyengar / DA24B020

## 0. Machine and reproduction
- Host CPU: 11th Gen Intel Core i7-11850H @ 2.50 GHz; Ubuntu VM in VirtualBox with 6 vCPUs, 11 GiB RAM
- Linux 7.0.0-38-generic, Python 3.13.3 (venv). Ray was started with `num_cpus=2` (assignment budget).
- The load generator runs inside the same VM as the server, so client and server compete for the same CPUs.

Reproduce:

    python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
    bash run_all.sh        # regenerates data/models and runs every part from the repo root

Code is in `partA/`-`partD/`; `run_all.sh` sets `PYTHONPATH` so the parts can import each other.
Generated outputs: `partA/loadtest_results.json`, `partB/gate_output.txt`, `partB/shadow_output.txt`,
`partC/verify_output.txt`, and every other log or table in `results/`.

Adapted from the Module 4 lecture notebooks (cited in file headers): request-id middleware and Prometheus
text layout (Part A), pyfunc wrapper and alias pattern (Part B), deployment/handle composition (Part C).

---

## Part A: REST service

### A1 Design (`eta_app.py`)
- **Schema:** pydantic model with per-field ranges (`hour` 0-23, `weekday` 0-6, `traffic_index` 0-1,
  `rain` in {0,1}, `weight_kg` > 0, ...), `extra="forbid"`, and a `model_validator` for the cross-field
  rule (distance_km > 150 together with n_stops > 20 is infeasible). Batch size 1-500.
- **Errors:** custom `RequestValidationError` handler returns
  `{"error":"validation_failed","details":[{"field","msg"}],"request_id"}` with 422. Any inference
  failure returns a generic `{"error":"internal_error","request_id"}` with 500, with no internals leaked.
- **Request ID:** one HTTP middleware reuses an incoming `X-Request-ID` or generates a UUID, and echoes it
  in the header and body of every response, including errors.
- **Metrics:** hand-written Prometheus text: counter `eta_requests_total{path,status}` and histogram
  `eta_request_latency_seconds` (10 buckets + `+Inf`, `_sum`, `_count`). `/metrics` does not count itself.
- **Model loading:** the joblib bundle is loaded once at import; `ETA_MODEL` selects v1/v2.

### A2 Tests (`test_eta_app.py`): 18 passed
Valid request; batch order (batch == single calls); out-of-range, missing field, wrong type, `rain=2`,
`weight_kg=0`; infeasible rule plus both boundary cases; empty batch and 501 rows rejected, 500 accepted;
request ID echoed, generated, and present on errors; metrics counters increase by exactly 1 for 200 and 422;
`/healthz`; a monkeypatched failing model gives a generic 500 with no leaked detail.

### A3.1 Load test: v1, 1 uvicorn worker, batch 1 (`loadtest_results.json`)

| concurrency | requests | rps | p50 ms | p95 ms | p99 ms | errors |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 491 | 122.8 | 7.9 | 9.9 | 12.1 | 0 |
| 2 | 489 | 122.2 | 15.8 | 22.5 | 26.6 | 0 |
| 4 | 411 | 102.8 | 38.5 | 61.9 | 71.2 | 0 |
| 8 | 398 | 99.5 | 79.8 | 125.2 | 139.2 | 0 |
| 16 | 395 | 98.8 | 165.0 | 233.4 | 261.5 | 0 |

### A3.2 Saturation and capacity
The load generator is closed-loop, so Little's Law applies: concurrency = throughput x latency.
A server with spare capacity would double its throughput when concurrency doubles. Here throughput is
already at its maximum (about 123 rps) at concurrency 1-2 and does not rise further; from then on latency
grows in proportion to concurrency. Check: at concurrency 8, 8 / 99.5 rps = 80 ms predicted vs 79.8 ms
measured p50; at concurrency 16, 16 / 98.8 = 162 ms vs 165 ms. The extra requests only queue.
**Saturation point: concurrency of about 2.** The slight drop from 123 to about 99 rps beyond that is
because the load generator's threads share the VM's CPUs and Python's GIL with more contention.

**Capacity under the SLO p95 <= 80 ms: about 103 rps** (concurrency 4, p95 = 61.9 ms). The next level,
concurrency 8, violates the SLO (p95 = 125.2 ms). The limit is a single Python process serving requests
one at a time.

### A3.3 Batch cost (concurrency 1)

| batch | req/s | p50 ms | ms per row |
|---:|---:|---:|---:|
| 1 | 125.0 | 7.9 | 8.0 |
| 100 | 94.0 | 9.5 | 0.106 |

A batch of 100 is about **75x cheaper per row**. Each request carries a large fixed cost (HTTP parsing,
JSON decoding, pydantic validation, DataFrame construction, sklearn input checks, JSON encoding), while
the marginal cost per row is tiny (Ridge is one vectorised dot product). Batching spreads the fixed cost
over 100 rows.

### A3.4 One change: `uvicorn --workers 2`

| concurrency | rps (1 worker) | rps (2 workers) | p95 ms (1 worker) | p95 ms (2 workers) |
|---:|---:|---:|---:|---:|
| 1 | 122.8 | 20.8 | 9.9 | 52.7 |
| 2 | 122.2 | 40.0 | 22.5 | 58.4 |
| 4 | 102.8 | 82.0 | 61.9 | 54.3 |
| 8 | 99.5 | 157.0 | 125.2 | 61.1 |
| 16 | 98.8 | 195.0 | 233.4 | 124.0 |

Two worker processes bypass the single-process GIL limit: peak throughput rises from about 99-123 to
195 rps, p95 at concurrency 16 falls from 233 to 124 ms, and **capacity under the SLO rises from about
103 rps (c=4) to 157 rps (c=8), +52%**.

The trade-off: a fixed latency floor of about 50 ms appeared at low concurrency (p50 at c=1 went from 7.9
to 48.6 ms), and throughput at c=1-4 equals concurrency / 0.05 s. The result reproduced on a second run.
Single curl requests against the 2-worker server took either about 10 ms or about 60 ms, so the extra
time is a fixed wait, not CPU queueing. It is most likely a networking or timer effect of multi-process
uvicorn in this VirtualBox setup; the cause was not investigated further. Conclusion: more workers help
when the service runs near saturation, but this deployment would need that floor removed before it could
be used at light load. (Note: with 2 workers each process keeps its own `/metrics` counters, so a scrape
sees only one worker.)

### A3.5 Why p95/p99 rather than the mean
Latency is right-skewed: a few very slow requests barely move the mean but are exactly what users notice
and what SLOs are written against. p95/p99 bound the experience of the slowest 5% / 1% of requests, and
the tail matters even more when one page makes many calls (with 20 calls, most page loads hit at least
one p95-level request).

---

## Part B: MLflow registry, promotion gate, shadow

### B1 Registry (`eta_mlflow.py register`)
`EtaPyfunc` wraps the joblib bundle (logged as an artifact) and returns a DataFrame with `eta_minutes`
(1 decimal) and `model_version`. Each model is logged with `infer_signature(input, real output)`, a
3-row input example, pinned `pip_requirements` (mlflow, scikit-learn, pandas, numpy, joblib at the
installed versions), and `code_paths`. Tracking store: `sqlite:///mlflow.db`.

| name | version | alias | model |
|---|---:|---|---|
| eta-model | 1 | prod | v1, Ridge pipeline |
| eta-model | 2 | candidate | v2, GradientBoosting |

### B2 Promotion gate (`decide()` is pure; `test_gate.py`: 15 passed)
Criteria (all inclusive at the threshold): relative MAE gain >= `min_rel_gain` (default 3%); candidate
single-row p95 <= `max_p95_ms` (10 ms); for the rush-hour slice (hours 7-9, 16-19) and the rain slice,
(cand - prod) / prod <= `max_slice_regression` (5%, relative). Tests cover just-inside and just-outside
values for every threshold, an exact-threshold case, a large overall win blocked by a slice regression,
custom thresholds, and purity. Evaluation data: `make_data(2000, seed=99)`; latency over 200 single-row
predictions after warm-up.

| | MAE | MAE rush | MAE rain | p95 ms |
|---|---:|---:|---:|---:|
| prod (v1) | 11.955 | 19.680 | 11.623 | 3.90 |
| candidate (v2) | 6.105 | 8.580 | 6.285 | 3.88 |

- Default thresholds: **promote = true**. Gain 48.9%; rush slice 56.4% better; rain slice 45.9% better;
  p95 3.9 ms.
- `min_rel_gain = 0.60`: **promote = false**. A 48.9% gain does not meet 60%; every other criterion
  still passes, so the output shows exactly which criterion blocked it.

### B3 Shadow comparison (`shadow_output.txt`)
The same 200 rows were sent to both `mlflow models serve` servers (prod on 5101, candidate on 5102), with
the order alternated per request.

| metric | value |
|---|---:|
| mean absolute difference | 9.48 min |
| requests differing by > 10 min | 35.0% |
| p95 latency prod / candidate | 13.22 / 13.28 ms |
| versions answering prod / candidate | v1 / v2 |
| MAE on these 200 rows, prod / candidate | 11.42 / 6.11 min |

**Recommendation:** promote v2, but through the canary (Part C), not a direct switch. On the same rows it
nearly halves the error at the same latency, and the gate's slice checks pass. But 35% of customers would
see their ETA change by more than 10 minutes, which is a large behavioural shift that should be watched on
live traffic first.

**Moving the alias does not change a running server.** An alias is only a pointer in the registry.
`mlflow models serve -m models:/eta-model@prod` resolves the alias once at start-up, loads that version
into memory and never checks the registry again. Evidence (`results/B3_alias_move.txt`): the 5101 server
answered `v1` before the move, the alias `prod` was moved to version 2, and the server still answered
`v1`; the alias was then restored.

Two ways to pick up a new version without dropping requests:
1. **Rolling / blue-green restart:** start new server instances (which resolve the alias again), wait for
   their readiness check (`/ping`), shift the load balancer to them, then drain and stop the old ones
   (e.g. a Kubernetes rolling update with readiness probes).
2. **In-process hot reload:** a background thread polls the alias, loads the new version next to the old
   one, and swaps the model reference atomically, so in-flight requests finish on the old model. (Ray
   Serve's `serve.run` with a new bundle does a rolling replica replacement in the same spirit.)

---

## Part C: Ray Serve sticky canary

### C1 Design (`eta_ray.py`)
- `Router` (1 replica, FastAPI ingress, 0.2 CPU) validates the request with the Part A schema plus a
  required `customer_id`, chooses the arm and forwards it through a deployment handle.
- `EtaProd`: v1, 2 replicas. `EtaCandidate`: v2, autoscaling 1-3 replicas. Both 0.3 CPU per replica.
- Routing: `bucket = first 8 bytes of sha256(customer_id) / 2^64`, a value in [0, 1) fixed per customer;
  v2 if `bucket < weight`, otherwise v1. Header `X-Beta: 1` forces v2.
- CPU budget: 0.2 + 2 x 0.3 + up to 3 x 0.3 = 1.7 <= 2 CPUs.

### C2 Verification (`verify_output.txt`): all 5 checks passed

| check | result |
|---|---|
| (a) share at weight 0.2 | 208 / 1000 = 0.208 (within 0.20 +/- 0.04) |
| (b) 200 customers, second call | 0 flips |
| (c) identical redeploy | 0 flips |
| (d) weight 0.2 -> 0.5 | 0 moved back to v1; 312 newly moved to v2; share 0.520 |
| (e) `X-Beta: 1` for 50 prod customers | 50/50 served by v2; without the header 10/10 still v1 |

(d) holds by construction: each customer's bucket value never changes, so raising the threshold can only
add customers to v2. All three deployments reported HEALTHY; each redeploy took about 6-10 s.

### C3.1 Why not Python's `hash()`
`hash()` on strings is salted with a random seed per process (hash randomisation, `PYTHONHASHSEED`). Each
router replica, each restart and each redeploy would map the same customer to a different bucket, so
stickiness would silently break and the canary share would not be reproducible. SHA-256 gives the same
value on every process and machine.

### C3.2 Why stickiness matters
- **Product:** a customer should not see ETAs for comparable deliveries jump between two models from one
  request to the next; inconsistent promises damage trust and create support tickets.
- **Analysis:** the customer is the unit of randomisation, so per-customer outcomes (complaints,
  late-delivery rate, repeat orders) can be attributed to exactly one arm. Mixing arms within a customer
  contaminates both groups and invalidates the comparison.

### C3.3 Autoscaling choices for the candidate

| setting | value | reason |
|---|---|---|
| `target_ongoing_requests` | 2 | a replica answers in a few ms; about 2 in-flight requests keeps it busy without queueing; at 10% traffic one replica is usually enough |
| `upscale_delay_s` | 5 | reacts quickly to a burst or to a weight increase, but ignores one-second spikes |
| `downscale_delay_s` | 30 | slower to scale down, to avoid flapping and repeated cold starts (each replica reloads the model) |
| `min / max_replicas` | 1 / 3 | always one warm replica; 3 is the most the 2-CPU budget allows (see C1) |

---

## Part D: Release gate

### D1 Smoke test (`smoke_eta.py`): exit 0 = GO, 1 = NO-GO
Seven checks against a live endpoint (works for Part A and the Part C router):
1. a valid request returns 200 with a finite ETA in (0, 2000) minutes;
2. served `model_version` equals `--expect-version`;
3. a 5-row batch equals the same rows sent singly (order preserved);
4. **sanity:** ETA does not decrease as distance goes 2 -> 10 -> 30 -> 80 -> 150 km;
5. **sanity:** ETA does not decrease as traffic goes 0 -> 0.5 -> 1;
6. invalid input (hour 30, infeasible delivery, empty batch) returns 422;
7. single-row p95 over 100 requests <= `--max-p95-ms` (default 80, the SLO).

Results (`results/D1_smoke.txt`), Part A server running v1:
- `--expect-version v1`: **7/7 -> GO, exit 0** (p95 = 8.6 ms).
- `--expect-version v2`: check 2 fails (served v1) -> **6/7 -> NO-GO, exit 1**.
- Against the Ray router (Part C, weight 0.1, `--customer-id cust-00000`, v1 bucket): checks 1-6 pass, but
  check 7 fails -> **6/7 -> NO-GO, exit 1** (`results/D1_smoke_ray.txt`). p95 was 103.3 ms right after
  deployment and 98.2 ms after 200 warm-up requests, so it is not a cold start: the proxy -> router ->
  replica hops cost far more inside this VM than Part A's single process (p95 8.6 ms). On this machine
  the Ray deployment would not pass the release gate, and the gate correctly blocked it.

### D2 Abort criteria for a 10% canary of v2
Abort = set the canary weight to 0 and alert on-call. Abort if any of these holds:
1. **Errors:** v2 5xx rate > 1% (or more than 2x v1's rate) over a rolling 5-minute window with at least
   200 v2 requests.
2. **Latency:** v2 p95 > 80 ms (the SLO) for 3 consecutive 1-minute windows, or v2 p95 > 1.5x v1 p95
   over 10 minutes.
3. **Accuracy on ground truth:** rolling MAE of v2 on completed deliveries is more than 5% worse than v1's
   over a 2-hour window with at least 300 completed v2 deliveries, overall or on the rush-hour or rain
   slice.
4. **Sanity / routing:** any non-finite, negative or > 1000-minute ETA (immediate abort); more than 40% of
   v2 predictions differing from a v1 shadow prediction by > 10 min over 15 minutes (the offline shadow
   baseline was 35%); or the observed v2 traffic share leaving 10 +/- 3% over 15 minutes (routing bug).

---

## Not tested / limitations
- Autoscaling of `EtaCandidate` under real load was configured but not exercised (the `extra_work_ms`
  hook exists for this).
- The cause of the ~50 ms latency floor with `--workers 2` was not investigated.
- `/metrics` is per process; with 2 workers the counters are not aggregated.
- All load tests ran with the load generator on the same VM as the server.
