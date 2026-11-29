"""Rows a call moves per chip (needed rows by owner chip), packets, and link rooflines, for a top-k set on the 8x4
torus (chips row-major, owner o = block % 32 on chip o: sp_axis 0)."""
import sys, numpy as np, torch
STRIPE, N, R, C, PAGE, B = 160, 32, 8, 4, 704, 12
def ring(d, n):
    d = abs(d) % n
    return min(d, n - d)
hop = np.array([[ring(a // C - b // C, R) + ring(a % C - b % C, C) for b in range(N)] for a in range(N)])
def stats(natural, max_rows, split=None, label=""):
    # natural: [N, rows, topk] per consumer chip
    cnt = np.zeros((N, N), np.int64)  # [consumer, owner]
    for i in range(N):
        need = np.unique(natural[i].ravel())
        need = need[(need >= 0) & (need < max_rows)]
        if split is not None:
            need = need[need // STRIPE < split // STRIPE]  # PREFIX part
        np.add.at(cnt[i], (need // STRIPE) % N, 1)
    remote = cnt.copy(); np.fill_diagonal(remote, 0)
    out, inn = remote.sum(0), remote.sum(1)
    byte_hops = (remote * hop.T).sum() * PAGE  # (consumer i, owner o): hops o->i
    egress_us = out.max() * PAGE / 200e3  # 8 links x 25 GB/s
    ingress_us = inn.max() * PAGE / 200e3
    load_us = byte_hops / (N * 8 * 25e3)  # every link busy, perfect balance
    pkts = out.max() / B / 8  # first-hop packets a port (12 rows a packet, 8 ports)
    print(f"{label}: needed rows/chip mean {cnt.sum(1).mean():.0f} max {cnt.sum(1).max()}; remote out max {out.max()} "
          f"mean {out.mean():.0f}, in max {inn.max()} mean {inn.mean():.0f}; mean hops {(remote*hop.T).sum()/remote.sum():.2f}; "
          f"first-hop packets/port ~{pkts:.0f}; roofline egress {egress_us:.0f} us, ingress {ingress_us:.0f} us, "
          f"link-load {load_us:.0f} us")
d = torch.load(sys.argv[1]) if len(sys.argv) > 1 else None
if d is not None:
    nat = d["indices"].reshape(N, -1, d["indices"].shape[-1]).numpy().astype(np.int64)
    cs = d["chunk_start"]
    stats(nat, cs + N * STRIPE, None, f"{sys.argv[1].split('/')[-1]} ALL")
    stats(nat, cs + N * STRIPE, cs, f"{sys.argv[1].split('/')[-1]} PREFIX")
