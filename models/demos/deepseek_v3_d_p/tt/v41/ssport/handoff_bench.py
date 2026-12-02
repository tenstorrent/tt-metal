"""handoff_bench.py HOST N [NEW] (ssport 12-02): a random N-token prompt (cold), rows [0, N) handed off; then a returning turn of
N + NEW tokens (prefix-cache hit on their side), rows [0, N + NEW) and the delta rows [N, N + NEW). Prints the timing of each."""
import importlib.util
import random
import sys
import time

spec = importlib.util.spec_from_file_location("ec", "/mnt/tt-data/sdawle/ssport/engine_client.py")
ec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ec)
host, N = sys.argv[1], int(sys.argv[2])
NEW = int(sys.argv[3]) if len(sys.argv) > 3 else 1536
rng = random.Random(N * 7 + 1)
ids = [rng.randrange(1000, 120000) for _ in range(N + NEW)]
c = ec.EngineClient(host)
for name, toks, lo in (
    ("cold", ids[:N], 0),
    ("return-full", ids[: N + NEW], 0),
    ("return-delta", ids[: N + NEW] + ids[:128], N + NEW),
):
    E = len(toks)
    t0 = time.time()
    b = c.prefill_rows(toks, lo, E)
    dt = time.time() - t0
    print(f"[bench] {name:12s} E {E:7,d} rows [{lo:,}, {E:,}) total {dt:6.2f} s  {b['timing']}", flush=True)
