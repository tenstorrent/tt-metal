"""Task 2017: the pass rule of the device proof, from the lane job's rows.jsonl (model-free).
Per cell: side off (key unset) and on (=1) stepped on the device, zero (=0) on the host, no failed row."""
import json, sys

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
clips = [r for r in rows if r.get("row") == "clip"]
bad = [r for r in rows if r.get("row") == "failed"]
ok = not bad and bool(clips)
for cell in sorted({r["cell"] for r in clips}):
    for side in ("off", "on", "zero"):
        c = [r for r in clips if r["cell"] == cell and r["side"] == side]
        dev = sum("stepped on the device" in json.dumps(r.get("log")) for r in c)
        lcm = sum("sampler: lcm" in json.dumps(r.get("log")) for r in c)
        want = 0 if side == "zero" else len(c)
        good = bool(c) and dev == want and lcm == len(c)
        ok = ok and good
        print(
            cell,
            side,
            "clips",
            len(c),
            "device step",
            dev,
            "lcm",
            lcm,
            "ok" if good else "NOT OK",
            "sha",
            sorted({(r.get("sha") or "")[:10] for r in c}),
            "audio",
            sorted({(r.get("audio_sha") or "")[:10] for r in c}),
            "misses",
            sum(sum((r.get("misses") or {}).values()) for r in c),
        )
for r in rows:
    if r.get("row") in ("load", "cell", "cut", "done"):
        print(json.dumps(r)[:240])
for r in bad:
    print("FAILED ROW", r.get("error", "")[-600:])
cells = {r["cell"] for r in clips}
ok = ok and cells == {"fl10p4", "st6"}
print("VERDICT", "pass" if ok else "fail", "cells", sorted(cells), "clips", len(clips), "failed rows", len(bad))
