"""handoff_bench2.py HOST N NEW (ssport 12-02): returning turns on a prompt already cached at their side: rows [N, N+NEW) only (the delta
a runner-side store would need), then the same with a 128-token tail."""
import importlib.util
import random
import sys
import time

spec = importlib.util.spec_from_file_location("ec", "/mnt/tt-data/sdawle/ssport/engine_client.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)
host, N, NEW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = random.Random(N * 7 + 1)
ids = [rng.randrange(1000, 120000) for _ in range(N + 4 * NEW)]
c = ec.EngineClient(host)
E0 = N + NEW
for i in range(3):
    E = E0 + (i + 1) * NEW // 128 * 128
    toks = ids[:E]
    lo = E0 + i * NEW // 128 * 128
    t0 = time.time()
    b = c.prefill_rows(toks, lo, E)
    dt = time.time() - t0
    print(f"[bench2] delta turn {i}: E {E:,} rows [{lo:,}, {E:,}) total {dt:5.2f} s  {b['timing']}", flush=True)
