# AI usage disclosure

**Tool:** Claude (Anthropic).

Claude helped me with the coding for all four parts and with writing and formatting `REPORT.md`.

I ran every script on my own machine (Ubuntu VM in VirtualBox, i7-11850H, 6 vCPUs, 11 GB RAM);
all numbers in `REPORT.md` and `results/` come from those runs. I checked each part myself
(tests, live requests, MLflow servers, Ray verification, smoke tests) and reported unexpected
results honestly, such as the ~50 ms floor with 2 uvicorn workers and the Ray router failing
the smoke test's latency check. Anything not run is listed under "Not tested / limitations"
in `REPORT.md`.
