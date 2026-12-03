"""Task 1202 step 2: what the authors' saved forwards and task 1189's clip records hold about time. Read only, small."""
import json, sys
from pathlib import Path
import torch

D = Path("/home/smarton/fasth3/data/t1124")
for ref in ("ref-r3", "ref-ex4-lx"):
    for k in range(4):
        f = torch.load(D / ref / f"forward{k:02d}.pt", map_location="cpu", weights_only=True)
        t = f["timestep"]
        print(ref, k, {n: (list(v.shape), str(v.dtype)) for n, v in f.items() if hasattr(v, "shape")})
        print("   timestep", t.dtype, list(t.shape), [repr(float(x)) for x in t.flatten()[:8]])
    rec = json.loads((D / ref / "record.json").read_text())
    print(ref, "record keys", sorted(rec)[:60])
    for key in ("sigmas", "video_sigmas", "audio_sigmas", "timesteps", "shift", "video_shift", "audio_shift", "steps"):
        if key in rec:
            print("   ", key, rec[key])
O = Path("/home/smarton/fasth3/data/t1189/out")
for lab in ("lx.d", "lx.e"):
    for p in sorted((O / lab).glob("*.json")):
        r = json.loads(p.read_text())
        print(p.name, "host", r.get("host_time_embedding"), "tshapes", r.get("timestep_shapes"), "vs", r.get("video_sigmas"), "as", r.get("audio_sigmas"))
