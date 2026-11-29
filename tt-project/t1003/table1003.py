"""table1003.py <results.jsonl>...: t1003's device records, per job kind (fasth3_ab's own table mixes job kinds and
drops every clip after a change of arm, which this task's order is made of).

First the clips in run order: fidelity the ring attention held, the request's program cache misses (the denoise is
not traced on 4x8: a miss is a compile, the cost a change of job kind must not pay twice), the rung, program count
and DRAM free. Then per job kind and arm the mean of the timed clips whose denoise compiled nothing, in parts that
sum to the clip (fasth3_ab.split): per-step x steps + stages = whole clip, residue named `other`."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fasth3_ab  # noqa: E402

for path in sys.argv[1:]:
    recs = [json.loads(ln) for ln in open(path) if ln.strip()]
    print(f"== {path}: {len(recs)} records")
    print(" #  clip                    kind  wall s  fidelity  misses enc/venc/dit/audio/vae  rung   programs      DRAM free MB/bank  1m load")
    for i, r in enumerate(recs):
        if "error" in r:
            print(f"{i:2d}  {r['task']:23s} FAILED {r['error'][:120]}")
            continue
        m = r["misses"]
        miss = "/".join(str(m.get(k, "-")) for k in ("encoder", "vae_encode", "denoising", "audio", "vae"))
        fid = "LoFi" if "LoFi" in r["fidelity_in_force"] else "HiFi2"
        print(
            f"{i:2d}  {r['task'] + '.' + r['fid'] + '.s' + str(r['seed']):23s} {r['kind']:5s} {r['wall_s']:6.2f}  {fid:8s}  "
            f"{miss:28s} {r['rung']:6d} {r['programs'][0]:5d}->{r['programs'][1]:<5d}  {r['dram_free_mb_per_bank']:8.1f}"
            f"            {r.get('load1', r.get('loadavg_1m', ''))}"
        )
    groups = defaultdict(list)
    for r in recs:
        if "error" not in r and r["kind"] == "timed":
            groups[(r["task"], r["fid"])].append(r)
    print()
    print("timed clips, mean s (n; clips whose denoise compiled are left out and named):")
    names = None
    for (task, fid), rs in groups.items():
        clean = [r for r in rs if not r["misses"].get("denoising")]
        left = [f"s{r['seed']} ({r['misses']['denoising']} denoise compiles, {r['wall_s']:.2f} s)" for r in rs if r not in clean]
        if not clean:
            print(f"{task}.{fid}: no clean clip; {', '.join(left)}")
            continue
        parts = [fasth3_ab.split(r) for r in clean]
        keys = list(parts[0])
        mean = {k: statistics.mean(p.get(k, 0.0) for p in parts) for k in keys}
        walls = [r["wall_s"] for r in clean]
        fw = [later for r in clean for _, later in fasth3_ab.stage_forwards(r)]
        steps = clean[0]["stage_steps"]
        print(
            f"{task}.{fid}: clip {statistics.mean(walls):.2f} s (n={len(clean)}, {min(walls):.2f}-{max(walls):.2f}), "
            f"stages {steps}; " + ", ".join(f"{k} {v:.2f}" for k, v in mean.items())
            + f"; sum {sum(mean.values()):.2f}" + (f"; left out: {', '.join(left)}" if left else "")
        )
