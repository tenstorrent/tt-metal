#!/usr/bin/env python3
"""t769: read the op sweep (sweep_<rows>.jsonl of test_t769_sweep.py) and print, per layer and row count, today's
table time, the best blocking overall, the best with fp32 Dst accumulation kept (subblock 2x2, the same numerics
as today) and the predicted saving per denoise step (one call per block, 50 blocks).
Usage: pick769.py <sweep dir> [rows...]"""
import json
import sys
from pathlib import Path

BLOCKS = 50
folder = Path(sys.argv[1])
for rows in sys.argv[2:] or ["9216", "6112"]:
    path = folder / f"sweep_{rows}.jsonl"
    if not path.exists():
        print(f"rows {rows}: no {path}")
        continue
    recs = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        recs[(rec["layer"], tuple(rec["key"]) if rec["key"] else None)] = rec
    done = (folder / f"sweep_{rows}.complete").exists()
    for layer in sorted({layer for layer, _ in recs}):
        table = recs.get((layer, None))
        timed = sorted((r["ms"], key) for (lay, key), r in recs.items() if lay == layer and key and r.get("ms"))
        failed = [key for (lay, key), r in recs.items() if lay == layer and key and not r.get("ms")]
        print(f"rows {rows} {layer}: complete={done} table {table and table['base']} {table and table['ms']} ms, "
              f"{len(timed)} timed, {len(failed)} failed or unfinished")
        if not (table and timed):
            continue
        exact = [(ms, key) for ms, key in timed if key[3] * key[4] <= 4]
        for label, picks in (("best", timed[:5]), ("best fp32 on", exact[:2])):
            for ms, key in picks:
                print(f"  {label}: {key} {ms} ms  saves {table['ms'] - ms:+.3f} ms/call, {(table['ms'] - ms) * BLOCKS:+.1f} ms/step")
