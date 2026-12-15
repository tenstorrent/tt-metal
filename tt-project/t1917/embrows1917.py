"""task 1917: where the device's prompt embeddings leave the CPU run's: by row norm, by low rows, by channel.
embrows1917.py <device pass .pt with key embeds> <cpu embeds.pt> <true rows>   (CPU only, a few seconds)"""
import sys

import torch


def pcc(a, b):
    a = a.double().flatten() - a.double().mean()
    b = b.double().flatten() - b.double().mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def runs(idx):
    out, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append((start, prev))
            start = prev = i
    if start is not None:
        out.append((start, prev))
    return out


dev = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["embeds"].float()
cpu = torch.load(sys.argv[2], map_location="cpu", weights_only=True).float()
n = int(sys.argv[3])
d = dev.reshape(-1, dev.shape[-1])[:n].double()
c = cpu.reshape(-1, cpu.shape[-1])[:n].double()
dc = d - d.mean(1, keepdim=True)
cc = c - c.mean(1, keepdim=True)
row = (dc * cc).sum(1) / (dc.norm(dim=1) * cc.norm(dim=1) + 1e-30)
nd, nc = d.norm(dim=1), c.norm(dim=1)
print(f"true rows {n}; row norm median device {float(nd.median()):.1f} cpu {float(nc.median()):.1f}; max device {float(nd.max()):.1f} (row {int(nd.argmax())}) cpu {float(nc.max()):.1f} (row {int(nc.argmax())})")

print("== ten rows whose norm differs most (absolute): row, device norm, cpu norm, row PCC")
gap = (nd - nc).abs()
order = torch.argsort(gap, descending=True)
for i in order[:10].tolist():
    print(f"row {i}: device {float(nd[i]):.1f} cpu {float(nc[i]):.1f} PCC {float(row[i]):.4f}")
print("== ten rows whose norm differs most (ratio, the larger over the smaller)")
ratio = torch.maximum(nd / (nc + 1e-30), nc / (nd + 1e-30))
order_r = torch.argsort(ratio, descending=True)
for i in order_r[:10].tolist():
    print(f"row {i}: device {float(nd[i]):.1f} cpu {float(nc[i]):.1f} ratio {float(ratio[i]):.2f} PCC {float(row[i]):.4f}")
if n > 63:
    ra = int((gap > gap[63]).sum()) + 1
    rr = int((ratio > ratio[63]).sum()) + 1
    print(f"== row 63: device {float(nd[63]):.1f} cpu {float(nc[63]):.1f} PCC {float(row[63]):.4f}; rank by absolute gap {ra}, by ratio {rr} of {n}")
for lo, hi in ((0, 8), (56, 72)):
    print(f"rows [{lo},{hi}) device/cpu norm, PCC: " + " ".join(f"{i}:{float(nd[i]):.0f}/{float(nc[i]):.0f},{float(row[i]):.3f}" for i in range(lo, min(hi, n))))

print("== rows with a large norm (over 5 times the median)")
for name, nn in (("device", nd), ("cpu", nc)):
    big = torch.nonzero(nn > 5 * nn.median()).flatten().tolist()
    print(f"{name}: {len(big)} rows, runs {runs(big)[:12]}; norms {[round(float(nn[i])) for i in big[:12]]}")
bigc = nc > 5 * nc.median()
if int(bigc.sum()) and int((~bigc).sum()):
    print(f"PCC over the cpu's large rows {pcc(d[bigc], c[bigc]):.4f}; over all other rows {pcc(d[~bigc], c[~bigc]):.4f}")

low = torch.nonzero(row < 0.9).flatten().tolist()
print(f"== the {len(low)} rows under 0.9: first {low[0] if low else None} last {low[-1] if low else None}; inside [0,286): {sum(1 for i in low if i < 286)}")
step = max(1, n // 8)
print("count by eighth: " + " ".join(f"[{lo},{min(n, lo + step)}):{sum(1 for i in low if lo <= i < lo + step)}" for lo in range(0, n, step)))
rs = runs(low)
print(f"runs: {len(rs)}; longest {sorted(rs, key=lambda r: r[0] - r[1])[:8]}")
lowm = torch.zeros(n, dtype=torch.bool)
lowm[low] = True
if low:
    print(f"norm of the low rows, median device {float(nd[lowm].median()):.1f} cpu {float(nc[lowm].median()):.1f}; of the others {float(nd[~lowm].median()):.1f} / {float(nc[~lowm].median()):.1f}")
    print(f"low rows that are large-norm rows of the cpu: {int((lowm & bigc).sum())}; PCC over all rows but the low ones {pcc(d[~lowm], c[~lowm]):.4f}")

print("== the 8 channels with most of the cpu's energy: channel, cpu share, device share, PCC of that channel over the rows")
en, ed = c.pow(2).sum(0), d.pow(2).sum(0)
top = torch.argsort(en, descending=True)[:8]
for j in top.tolist():
    print(f"channel {j}: cpu {float(en[j] / en.sum()):.4f} device {float(ed[j] / ed.sum()):.4f} PCC {pcc(d[:, j], c[:, j]):.4f} rel RMS {float((d[:, j] - c[:, j]).norm() / c[:, j].norm()):.3f}")
print(f"the 8 together: cpu share {float(en[top].sum() / en.sum()):.4f} device share {float(ed[top].sum() / ed.sum()):.4f} PCC {pcc(d[:, top], c[:, top]):.4f} rel RMS {float((d[:, top] - c[:, top]).norm() / c[:, top].norm()):.3f}")
keep = torch.ones(c.shape[1], dtype=torch.bool)
keep[top] = False
print(f"all other channels: PCC {pcc(d[:, keep], c[:, keep]):.4f}")
if int(bigc.sum()):
    print(f"the 8 channels over the cpu's large rows: PCC {pcc(d[bigc][:, top], c[bigc][:, top]):.4f}; over all other rows {pcc(d[~bigc][:, top], c[~bigc][:, top]):.4f}")
    print(f"share of the 8 channels' cpu energy that sits in the large rows: {float(c[bigc][:, top].pow(2).sum() / c[:, top].pow(2).sum()):.4f}")
