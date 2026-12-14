#!/usr/bin/env python3
# FastH3 task 1876: mkproj1876.py [PKG_DIR] [OUT_FILE]
# Rebuilds the authors' fp32 proj_in.pt [1, 33264, C] float32 (video stream in the authors' order: the 1008
# condition rows first, then the 32256 target rows) from x.pt and projWb.pt of the block-0 package:
#   proj_in = x @ W.T + b   in float64, stored float32. 2 threads. Checks itself on the rows kept in projWb.pt.
import hashlib
import os
import sys
from pathlib import Path

import torch

torch.set_num_threads(2)
d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
out_file = Path(sys.argv[2]) if len(sys.argv) > 2 else d / "proj_in.pt"
x = torch.load(d / "x.pt", map_location="cpu")
p = torch.load(d / "projWb.pt", map_location="cpu")
w, b = p["W"].double(), p["b"].double()
x2 = x.reshape(-1, x.shape[-1]).double()
out = torch.empty(x2.shape[0], w.shape[0], dtype=torch.float32)
for i in range(0, x2.shape[0], 2048):
    out[i:i + 2048] = (x2[i:i + 2048] @ w.T + b).float()
ref = p["check_values"].double()
got = out[p["check_rows"]].double()
rel = float((got - ref).norm() / ref.norm())
worst = float((got - ref).abs().max())
out = out.reshape(*x.shape[:-1], w.shape[0])
torch.save(out, str(out_file) + ".tmp")
os.replace(str(out_file) + ".tmp", out_file)
sha = hashlib.sha256(out.numpy().tobytes()).hexdigest()[:12]
print(f"MKPROJ1876 {out_file}: shape {list(out.shape)} {str(out.dtype).replace('torch.', '')}, sha256[:12] of the "
      f"tensor bytes {sha}; against the authors' rows kept in projWb.pt ({ref.shape[0]} rows): rel L2 {rel:.3e}, "
      f"max abs {worst:.3e}: {'ok' if rel <= 1e-5 else 'BAD'}")
sys.exit(0 if rel <= 1e-5 else 7)
