"""task 1917: the device's prompt embeddings against the CPU run's, on the true token rows only and by token row.
embcmp1917.py <device pass .pt with key embeds> <cpu embeds.pt> <true rows>   (CPU only, a few seconds)"""
import sys

import torch


def pcc(a, b):
    a = a.double().flatten() - a.double().mean()
    b = b.double().flatten() - b.double().mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


dev = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["embeds"].float()
cpu = torch.load(sys.argv[2], map_location="cpu", weights_only=True).float()
n = int(sys.argv[3])
dev = dev.reshape(-1, dev.shape[-1])
cpu = cpu.reshape(-1, cpu.shape[-1])
print(f"shapes device {list(dev.shape)} cpu {list(cpu.shape)} true rows {n}")
d, c = dev[:n], cpu[:n]
print(f"true rows [0,{n}): PCC {pcc(d, c):.6f} rel RMS {float((d - c).norm() / c.norm()):.4f}")
if dev.shape[0] > n:
    pad = dev[n:]
    print(f"device padded rows [{n},{dev.shape[0]}): abs mean {float(pad.abs().mean()):.5f} (true rows {float(d.abs().mean()):.5f})")
    if cpu.shape[0] >= dev.shape[0]:
        print(f"all {dev.shape[0]} rows: PCC {pcc(dev, cpu[:dev.shape[0]]):.6f}")
dc = d.double() - d.double().mean(1, keepdim=True)
cc = c.double() - c.double().mean(1, keepdim=True)
row = (dc * cc).sum(1) / (dc.norm(dim=1) * cc.norm(dim=1) + 1e-30)
q = torch.quantile(row, torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0], dtype=torch.double))
print("by token row, PCC min/p5/p25/median/p75/p95/max: " + " ".join(f"{float(v):.4f}" for v in q))
print(f"token rows under 0.9: {int((row < 0.9).sum())} of {n}; under 0.5: {int((row < 0.5).sum())}")
for lo in range(0, n, max(1, n // 8)):
    hi = min(n, lo + max(1, n // 8))
    print(f"rows [{lo},{hi}): PCC {pcc(d[lo:hi], c[lo:hi]):.4f} median row PCC {float(row[lo:hi].median()):.4f} rms device {float(d[lo:hi].pow(2).mean().sqrt()):.4f} cpu {float(c[lo:hi].pow(2).mean().sqrt()):.4f}")
en = c.pow(2).sum(0)
top = torch.argsort(en, descending=True)[:8]
print("cpu energy share of the 8 largest of 5120 channels: " + f"{float(en[top].sum() / en.sum()):.4f}")
keep = torch.ones(c.shape[1], dtype=torch.bool)
keep[top] = False
print(f"true rows without those 8 channels: PCC {pcc(d[:, keep], c[:, keep]):.6f}")
