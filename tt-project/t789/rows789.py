# t789: rows from the driver's per-gen records (results.jsonl of test_t789_drive.py), one block per file.
# Per (forwards, k, scale) (scale: MINIMAX_H3_LOWRES_SCALE, blank = its default 1/2): median wall, median of each pipeline section, median duration of each denoise step, and for
# k > 0 the change against k=0 of the same file (same job set, same node): wall, sections, steps, and the residue
# (wall change minus the changes of all sections), so each row reconciles. Sections may nest: read the names.
# Usage: rows789.py <results.jsonl>...
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def med(xs):
    return round(st.median(xs), 3)


for path in sys.argv[1:]:
    recs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not recs:
        continue
    hosts, jobs = sorted({r["host"] for r in recs}), sorted({r["job"] for r in recs})
    print(f"== {path}: {len(recs)} gens, {recs[0]['frames']} frames, env {recs[0]['env']}, node {hosts}, jobs {jobs}")
    print("-- warm-up gens in order: kind forwards k wall_s job cache_misses, step durations")
    for r in recs:
        if r["kind"] != "timed":
            d = [round(b - a, 2) for a, b in zip([0.0] + r["step_end_s"], r["step_end_s"])]
            print(f"   {r['kind']:5} f{r['forwards']} k{r['k']}{r.get('scale') and '@' + r['scale'] or ''} {r['wall_s']:8.2f} job {r['job']} {r['cache_misses']} {d}")
    cells = defaultdict(list)
    for r in recs:
        if r["kind"] == "timed":
            cells[(r["forwards"], r["k"], r.get("scale", ""))].append(r)
    base = {}
    for (fw, k, scale), rs in sorted(cells.items()):
        walls = [r["wall_s"] for r in rs]
        names = sorted({n for r in rs for n in r["sections_s"]})
        secs = {n: med([r["sections_s"].get(n, 0.0) for r in rs]) for n in names}
        durs = [[b - a for a, b in zip([0.0] + r["step_end_s"], r["step_end_s"])] for r in rs]
        per = [med([d[i] for d in durs]) for i in range(min(len(d) for d in durs))]
        wall = med(walls)
        print(f"-- f{fw} k{k}{scale and '@' + scale}: n={len(rs)} seeds {sorted(r['seed'] for r in rs)} jobs {sorted({r['job'] for r in rs})}")
        print(f"   wall median {wall} s (min {min(walls):.3f}, max {max(walls):.3f}); sections {secs}")
        print(f"   step durations (median; step 0 starts with the denoising section): {per} sum {sum(per):.3f}")
        print(f"   export median {med([r.get('export_s', 0.0) for r in rs])} s (not in wall)")
        if k == 0:
            base[fw] = (wall, secs, per)
        elif fw in base:
            bw, bs, bp = base[fw]
            ds = {n: round(secs.get(n, 0.0) - bs.get(n, 0.0), 3) for n in sorted(set(secs) | set(bs))}
            print(f"   against k0: wall {wall - bw:+.3f} s; sections {ds}; steps sum {sum(per) - sum(bp):+.3f} s")
            print(f"   residue (wall change minus all section changes): {wall - bw - sum(ds.values()):+.3f} s")
        for line in rs[len(rs) // 2]["log"]:
            print(f"   log s{rs[len(rs) // 2]['seed']}: {line[:400]}")
