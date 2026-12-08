#!/usr/bin/env python3
"""same1491.py <label A> <label B>: for each row clip both arms rendered, say whether the start noise, the final
latents and the frames are byte-identical (the sha256 fields each clip's json carries), and the forwards of each.
Reads only the json files under /home/smarton/fasth3/data/t1491/out/<label>/. Prints one line a clip and a total."""
import json, pathlib, sys
ROOT = pathlib.Path("/home/smarton/fasth3/data/t1491/out")
a, b = sys.argv[1], sys.argv[2]
n = same = 0
for fa in sorted((ROOT / a).glob(f"{a}-*.json")):
    clip = fa.name[len(a) + 1:-5]
    fb = ROOT / b / f"{b}-{clip}.json"
    if clip.startswith("w") or not fb.exists():
        continue
    ja, jb = json.loads(fa.read_text()), json.loads(fb.read_text())
    noise = ja.get("noise_sha256") == jb.get("noise_sha256")
    lat = ja.get("latent_sha256") == jb.get("latent_sha256")
    fr = ja.get("frames_sha256") == jb.get("frames_sha256")
    fwd = lambda j: " ".join(f"{x:.2f}" for x in (j.get("forwards") or [])[:6]) if isinstance(j.get("forwards"), list) else str(j.get("forwards"))
    n += 1
    same += bool(lat)
    print(f"{clip}: noise {'same' if noise else 'DIFF'}, latents {'same' if lat else 'DIFF'}, frames {'same' if fr else 'DIFF'}, call_s {ja.get('call_s')} | {jb.get('call_s')}, forwards {fwd(ja)} | {fwd(jb)}")
print(f"TOTAL {a} against {b}: {n} clips in both, latents byte-identical in {same}")
