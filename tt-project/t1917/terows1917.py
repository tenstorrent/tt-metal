"""task 1917: the text encoder three ways: the authors' encoder in fp32, the same in bfloat16, and the device's.
terows1917.py <device pass .pt with key embeds> <fp32 embeds.pt> <bf16 embeds.pt> <true rows> [rows to list]   (CPU only, seconds)"""
import sys

import torch

ROWS = [0, 34, 58, 62, 64, 1275, 1965, 1334, 1117, 1081, 814, 1281, 1417]


if len(sys.argv) > 5:  # the rows to list, e.g. 0,63,67,69,87 (the Flash voice job)
    ROWS = [int(x) for x in sys.argv[5].split(",")]


def load(path):
    if path.endswith(".npy"):  # a device dump (prompt-embeds-v0.npy): the true rows come first
        import numpy as np

        return torch.from_numpy(np.load(path, mmap_mode="r")[..., : int(sys.argv[4]), :].astype("float32"))
    t = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(t, dict) and "values" in t:  # a text-state.pt of the CPU rigs
        t = t["values"]["prompt_embeds"]
    elif isinstance(t, dict):
        t = t["embeds"]
    return t.float()


n = int(sys.argv[4])
T = {}
for name, path in (("device", sys.argv[1]), ("fp32", sys.argv[2]), ("bf16", sys.argv[3])):
    t = load(path)
    T[name] = t.reshape(-1, t.shape[-1])[:n].double()
    print(f"{name}: {path} shape {tuple(t.shape)}")
N = {k: v.norm(dim=1) for k, v in T.items()}


def rowpcc(a, b):
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-30)


def pcc(a, b):
    a = a.flatten() - a.mean()
    b = b.flatten() - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


P = {}
for a, b in (("bf16", "fp32"), ("device", "bf16"), ("device", "fp32")):
    r = rowpcc(T[a], T[b])
    P[(a, b)] = r
    q = torch.quantile(r, torch.tensor([0.05, 0.25, 0.5, 0.75], dtype=r.dtype)).tolist()
    rel = float((T[a] - T[b]).norm() / (T[b].norm() + 1e-30))
    print(f"== {a} against {b}: whole PCC {pcc(T[a], T[b]):.4f} rel RMS {rel:.3f}; by row: min {float(r.min()):.4f} (row {int(r.argmin())}) "
          f"p5 {q[0]:.4f} p25 {q[1]:.4f} median {q[2]:.4f} p75 {q[3]:.4f}; rows under 0.9: {int((r < 0.9).sum())} of {n}")
print("== row norms median: " + " ".join(f"{k} {float(v.median()):.1f}" for k, v in N.items()))
print("== rows with a large norm (over 5 times the median)")
for k, v in N.items():
    big = torch.nonzero(v > 5 * v.median()).flatten().tolist()
    print(f"{k}: {len(big)} rows {big[:16]}; norms {[round(float(v[i])) for i in big[:16]]}")
print("== listed rows: row, norm fp32 / bf16 / device, row PCC bf16-fp32 / device-bf16 / device-fp32")
for i in ROWS:
    if i < n:
        print(f"row {i}: {float(N['fp32'][i]):.0f} / {float(N['bf16'][i]):.0f} / {float(N['device'][i]):.0f}; "
              f"{float(P[('bf16', 'fp32')][i]):.4f} / {float(P[('device', 'bf16')][i]):.4f} / {float(P[('device', 'fp32')][i]):.4f}")
# the same whole figures without the huge rows of any of the three
keep = torch.ones(n, dtype=torch.bool)
for v in N.values():
    keep &= v <= 5 * v.median()
print(f"== without the {int((~keep).sum())} rows that are huge in any of the three:")
for a, b in (("bf16", "fp32"), ("device", "bf16"), ("device", "fp32")):
    rel = float((T[a][keep] - T[b][keep]).norm() / (T[b][keep].norm() + 1e-30))
    print(f"{a} against {b}: whole PCC {pcc(T[a][keep], T[b][keep]):.4f} rel RMS {rel:.3f}")
# ten rows where bf16 leaves fp32 most, and device leaves bf16 most (by row PCC)
for a, b in (("bf16", "fp32"), ("device", "bf16")):
    o = torch.argsort(P[(a, b)])[:10].tolist()
    print(f"== lowest row PCC, {a} against {b}: " + " ".join(f"{i}:{float(P[(a, b)][i]):.3f}" for i in o))
