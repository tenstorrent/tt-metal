"""Task 1970, piece 1: read one job's rows. python gate1970.py <out/label folder>
Byte-equality of every clip (frames and sound sha256) between the before tree and the task's head, per recipe,
pictures kind and seed, warm clips too; then seconds per arm with the stage split, host load and chip clock over
the timed clips; a merged rows.jsonl for `fasth3_ab.py table --reconcile`."""

import json
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
rows = {}
for arm in ("before", "after"):
    f = root / arm / "rows.jsonl"
    rows[arm] = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    for r in rows[arm]:
        if r.get("row") == "load":
            print(f"{arm}: module {r['module']}, threaded {r['threaded']}, load {r['load_s']} s")
clips = {a: [r for r in rs if r.get("row") == "clip"] for a, rs in rows.items()}
with open(root / "rows.jsonl", "w") as out:
    for a in ("before", "after"):
        for r in clips[a]:
            out.write(json.dumps({**r, "job": root.name}) + "\n")

key = lambda r: (r["recipe"], r["kind"], r["pictures"], r["shift"], r["seed"])
after = {key(r): r for r in clips["after"]}
print("\nbyte-equality (frames sha256, sound sha256), before against after")
same = total = 0
for r in clips["before"]:
    o = after.get(key(r))
    if o is None:
        print(f"  {key(r)}: no after clip")
        continue
    v, s = r["sha"] == o["sha"], r["audio_sha"] == o["audio_sha"]
    total += 1
    same += v and s
    print(
        f"  {r['recipe']:5} {r['kind']:5} pictures {r['pictures']:5} seed {r['seed']}: frames {'equal' if v else 'DIFFER'}"
        f" sound {'equal' if s else 'DIFFER'}  {r['sha'][:12]} {r['audio_sha'][:12]}  shape {r['shape']}"
    )
print(f"byte-equal pairs: {same} of {total} ({len(clips['before'])} before clips, {len(clips['after'])} after clips)")

print("\nseconds, timed clips (mean; n; min-max of the wall), parts from the pipeline's sections")
cells = defaultdict(list)
for a in ("before", "after"):
    for r in clips[a]:
        if r["kind"] == "timed":
            cells[(r["recipe"], r["pictures"], a)].append(r)
mean = lambda xs: sum(xs) / len(xs)
print(
    "  recipe pictures arm     n  wall   (min-max)      encoder vae_enc enc+pic denoise decode audio residue load1      aiclk"
)
for (recipe, pictures, a), rs in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "before")):
    sec = lambda name: mean([r["sections_s"].get(name, 0.0) for r in rs])
    wall = [r["wall_s"] for r in rs]
    parts = [sec(n) for n in ("encoder", "vae_encode", "denoising", "vae", "audio")]
    clk = [c for r in rs for c in (r.get("aiclk") or [])]
    print(
        f"  {recipe:6} {pictures:8} {a:6} {len(rs):2}  {mean(wall):.3f}  ({min(wall):.3f}-{max(wall):.3f})  {parts[0]:.3f}   {parts[1]:.3f}"
        f"   {parts[0] + parts[1]:.3f}   {parts[2]:.3f}   {parts[3]:.3f}  {parts[4]:.3f}  {mean(wall) - sum(parts):.3f}"
        f"   {min(r['load1'] for r in rs)}-{max(r['load1'] for r in rs)}  {min(clk) if clk else None}-{max(clk) if clk else None}"
    )
print("\nafter minus before (s a clip; the change acts on encoder + vae_encode, the rest is untouched code)")
for (recipe, pictures, a), rs in sorted(cells.items()):
    if a != "after" or (recipe, pictures, "before") not in cells:
        continue
    b = cells[(recipe, pictures, "before")]
    d = lambda f: mean([f(r) for r in rs]) - mean([f(r) for r in b])
    pic = lambda r: r["sections_s"].get("encoder", 0.0) + r["sections_s"].get("vae_encode", 0.0)
    print(
        f"  {recipe:6} {pictures:6}: wall {d(lambda r: r['wall_s']):+.3f}  encoder + vae_encode {d(pic):+.3f}"
        f"  denoising {d(lambda r: r['sections_s'].get('denoising', 0.0)):+.3f}  decode {d(lambda r: r['sections_s'].get('vae', 0.0)):+.3f}"
    )
