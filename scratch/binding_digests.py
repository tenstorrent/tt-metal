# t1892: per-tensor digests of the saved par.pt of broker jobs 194 (side par, F=8) and 195 (side par0, F=1).
# Digest: sha256 over tensor.contiguous().numpy().tobytes() (C order, little endian); read today from the saved files.
import hashlib, json, sys
import torch

D = "/home/smarton/fasth3/data/t1886/par"
out = {}
for job, side in (("194", "par"), ("195", "par0")):
    p = torch.load(f"{D}/{side}/par.pt", map_location="cpu", weights_only=True)
    for case, k in p.items():
        for name, t in k.items():
            if not torch.is_tensor(t):
                continue
            h = hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
            out.setdefault(case, {}).setdefault(name, {})[job] = (h, str(t.dtype).replace("torch.", ""), list(t.shape))
lines = []
for case in out:
    for name, j in out[case].items():
        a, b = j.get("194"), j.get("195")
        if a and b and a[0] == b[0]:
            lines.append(f"{case} {name} {a[1]} {a[2]} 194=195 {a[0]}")
        else:
            for jid, v in (("194", a), ("195", b)):
                if v:
                    lines.append(f"{case} {name} {v[1]} {v[2]} {jid} {v[0]}")
                else:
                    lines.append(f"{case} {name} - - {jid} not-saved")
print("\n".join(lines))
