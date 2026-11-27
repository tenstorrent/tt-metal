"""t790 summary table: stage rows (median over the timed reps) and VBench means per unit. Reads data/t790 only."""
import json
import re
import statistics as st
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t790")
med = lambda xs: round(st.median(xs), 3) if xs else None  # noqa: E731
for unit in ("fasth3_f158", "fasth3sol_f158", "eros4_f158", "fasth3_f243", "fasth3sol_f243", "eros4_f243"):
    log = R / "out" / unit / "results.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
    timed = [r for r in rows if r["kind"] == "timed"]
    print(f"== {unit}: {len(timed)} timed gens, done={(R / 'out' / unit / 'done.r5').exists()}")
    if timed:
        later = [x for r in timed for x in r["step_ms"]]  # steps 2 on, end to end (the step-start hook finds nothing on this tree)
        first = [r["denoising_s"] - sum(r["step_ms"]) / 1e3 - (r["denoise_tail_s"] or 0) for r in timed]
        print(f"   sol {sorted({r.get('sol', '0') for r in timed})} forwards {sorted({r['forwards'] for r in timed})} rungs {timed[0].get('rungs')} host {timed[0]['host']}")
        print(f"   step ms: first with its setup {med([x * 1e3 for x in first])}"
              f" later median {med(later)} min {min(later, default=None)} max {max(later, default=None)}")
        for k in ("wall_s", "encoder_s", "denoising_s", "preamble_s", "denoise_tail_s", "audio_s", "vae_s", "other_s"):
            print(f"   {k:15s} median {med([r[k] for r in timed if r.get(k) is not None])}"
                  f"  per seed {[r.get(k) for r in sorted(timed, key=lambda r: r['rep'])]}")
        print(f"   cache misses {[r.get('cache_misses') for r in timed][:2]}")
    vb = {}
    for s in range(5):
        m = None
        for p in (R / "vb" / f"{unit}_s{s}.log", R / "vb" / f"{unit}_s{s}.exa.out"):  # .exa.out: one clip sent to exabox
            m = m or (re.search(r"^VB (\{.*\})$", p.read_text(), re.M) if p.exists() else None)
        if m:
            vb[s] = {k: v for k, v in json.loads(m.group(1)).items() if isinstance(v, (int, float))}
    for k in sorted({k for d in vb.values() for k in d}):
        vals = [vb[s][k] for s in sorted(vb) if k in vb[s]]
        print(f"   VB {k:24s} mean {st.mean(vals):.4f}  per seed {[round(v, 4) for v in vals]}")
audio = R / "sheets" / "audio.txt"
print("== audio levels (not listened to)\n" + (audio.read_text() if audio.exists() else "none"))
