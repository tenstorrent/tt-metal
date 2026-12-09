"""Task 1623 Step C: cut every 8th packed device row of the tensors the replay only needs on its query rows."""
import sys

import torch

D, ST, blocks = sys.argv[1], sys.argv[2], sys.argv[3:]
for b in blocks:
    for t in ("q", "qn", "att", "ares", "gate"):
        x = torch.load(f"{D}/block{b}-{t}.pt", map_location="cpu", weights_only=False)
        y = x[..., ::8, :].clone()
        torch.save(y, f"{ST}/block{b}-{t}-s8.pt")
        print(f"block{b}-{t}: {tuple(x.shape)} -> {tuple(y.shape)}", flush=True)
