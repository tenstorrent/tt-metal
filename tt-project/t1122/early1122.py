"""early1122.py <clip name>...: the text of the early notify (update of 23:00 PST 12-01): one line an arm from the job's own records.
No reading, crops or measures: file names, attention mode, speed defaults still on, device seconds."""
import json
import sys
from pathlib import Path

OUT = Path("/home/smarton/fasth3/private/served-vs-dense")
ARM = {"a": "as served", "b": "every forward dense", "c": "every forward dense, no low-res first forwards", "d": "c + main's matmul fidelity, no step cache, no AdaLN precompute", "e": "tt-metal main"}
rows = {}
for line in (OUT / "clips" / "index.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[r["name"]] = r
out, noise, jobs = [], set(), set()
for name in sys.argv[1:]:
    r = rows.get(name)
    if r is None:
        out.append(f"- {name}: not exported yet")
        continue
    p = r["pattern_ran"]
    low, dense, sparse = p.count("L"), p.count("d"), p.count("s")
    mode = f"{low} low-res + {dense} dense + {sparse} sparse forwards ({p})" if low or sparse else f"all {dense} forwards dense ({p})"
    on = []
    if sparse:
        on.append(f"Sol-Attn ({r['sol_schedule']})")
    if low:
        on.append(f"low-res first {low} forwards (latent {r['lowres_latent']})")
    variant = (r.get("label") or "").partition(".")[2]
    if variant not in ("d", "e"):
        on += ["ltx-rt matmul fidelity", "AdaLN precompute", "ltx-rt VAE decode"]
    elif variant == "d":
        on.append("ltx-rt VAE decode code (its matmuls at HiFi4)")
    if r.get("ring_matmul_lofi"):
        on.append("LoFi ring matmuls")
    steps = r["step_s"]
    noise.add(json.dumps(r["noise_sha256"]))
    jobs.add(str(r.get("job")))
    out.append(f"- clips/{name}.mp4: arm {r['mode']} ({ARM.get(r['mode'], r['mode'])}); {mode}; speed defaults still on: {', '.join(on) or 'none'}; "
               f"no step cache; device {r['render_s']} s the clip, {round(sum(steps), 2)} s in its {len(steps)} forwards (last forward {steps[-1]} s)")
got = [rows[n] for n in sys.argv[1:] if n in rows]
label = got[0].get("label", "") if got else ""
model = {"hf": "HyperFlow 8 forwards", "lx": "LightX2V 4 forwards"}.get(label.partition(".")[0], label)
tree = {"e": "tt-metal main ef845e9eb28a as it is (Parshwa's code: no Sol-Attn, no low-res first forwards, none of ltx-rt's speed defaults)",
        "d": "ltx-rt 9cf21b09f31b (the served commit's python on build 637749d9365e) with our optimizations switched back at load: accurate attention matmuls, "
             "HiFi4 QKV / FF-up / SDPA / VAE-decoder matmuls, no step cache, no AdaLN precompute; per clip Sol-Attn off and no low-res first forwards"}.get(
    label.partition(".")[2], "ltx-rt 9cf21b09f31b (the served commit's python on build 637749d9365e)")
cells = sorted({f"case {r['case']} ({r.get('kind', 'text')}), {r['seconds']} s, seed {r['seed']}" for r in got})
head = (f"task #1122, clips posted before any reading (no crops, no measures yet; nobody watched them): {model}, base H3, 1344x768; {'; '.join(cells)}; "
        f"blx04 job {', '.join(sorted(jobs))}; tree: {tree}. Folder {OUT}/ :")
same = "one start noise in all of them (one noise sha256 in the records)" if len(noise) == 1 else f"start noise by clip: {sorted(noise)}"
tail = (f"{same}; seed 42 at 10 s on the served tree draws video 3fde9827836fc7a0 / audio 5db5528fac75b9a4. The first clip of a process carries one-time set-up in its seconds. "
        f"Export: x264 veryfast crf 17, no sharpen. Records: {OUT}/clips/index.jsonl. Crops, strips, pairs and my reading follow.")
print("\n".join([head, *out, tail]))
