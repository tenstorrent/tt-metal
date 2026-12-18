# Summarize a tracy ops_perf_results CSV of test_prefill perf: device kernel time per op kind and per forward call.
# Usage: python prefill_prof.py <ops_perf_results.csv | profiler output folder>
import glob
import os
import sys

import pandas as pd

p = sys.argv[1]
if os.path.isdir(p):
    p = sorted(glob.glob(os.path.join(p, "reports", "*", "ops_perf_results_*.csv")))[-1]
d = pd.read_csv(p, low_memory=False)
d = d[d["DEVICE KERNEL DURATION [ns]"].notna()].copy()
d["us"] = d["DEVICE KERNEL DURATION [ns]"].astype(float) / 1e3
d["gap_us"] = d["OP TO OP LATENCY [ns]"].astype(float).fillna(0) / 1e3


def kind(row):
    op = str(row["OP CODE"])
    attrs = str(row["ATTRIBUTES"])
    if "ScaledDotProductAttention" in op or "SDPA" in op.upper():
        return (
            "sdpa_sliding"
            if "sliding_window_size=1024" in attrs or "'sliding_window_size': '1024'" in attrs
            else "sdpa_full"
        )
    if op.startswith("Matmul") or "matmul" in op.lower():
        n = row.get("INPUT_1_X_PAD[LOGICAL]", "")
        k = row.get("INPUT_0_X_PAD[LOGICAL]", "")
        return f"matmul K{k} N{n}"
    return op


d["kind"] = d.apply(kind, axis=1)
# split into forward calls at each Embedding that follows an LM-head-sized matmul (or simply each Embeddings op)
emb = d.index[d["OP CODE"].astype(str).str.contains("Embedding")].tolist()
print(f"{len(d)} ops, {len(emb)} embeddings")
calls = []
lm = d.index[d["kind"].str.contains("N262144")].tolist()
start = d.index[0]
for e in lm:
    calls.append((start, e))
    start = e + 1
for ci, (a, b) in enumerate(calls):
    s = d.loc[a:b]
    tot = s["us"].sum()
    gaps = s["gap_us"].sum()
    print(f"\n== forward {ci}: {len(s)} ops, device kernel sum {tot / 1e3:.1f} ms, op-to-op gaps {gaps / 1e3:.1f} ms")
    g = s.groupby("kind").agg(n=("us", "size"), ms=("us", lambda x: x.sum() / 1e3), cores=("CORE COUNT", "max"))
    g = g.sort_values("ms", ascending=False)
    for k, r in g.iterrows():
        print(f"   {k[:60]:60s} n={int(r.n):4d} {r.ms:9.2f} ms  {100 * r.ms * 1e3 / tot:5.1f}%  cores {r.cores}")
