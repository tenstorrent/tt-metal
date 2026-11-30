#!/usr/bin/env python
"""t1037: per-channel statistics of the saved latents (small pass, learned upscale, full-size pass). python -I; paths as arguments."""
import sys

import torch
from safetensors.torch import load_file

torch.set_num_threads(4)
for p in sys.argv[1:]:
    d = load_file(p)
    print(p.rsplit("/", 1)[-1], {k: (list(v.shape), str(v.dtype)) for k, v in d.items()})
    x = d["latent"].float()
    cm = x.mean(dim=(0, 2, 3, 4))
    cs = x.std(dim=(0, 2, 3, 4))
    print("  all: mean %.4f std %.4f min %.2f max %.2f" % (x.mean(), x.std(), x.min(), x.max()))
    print("  ch mean:", " ".join("%.2f" % v for v in cm))
    print("  ch std: ", " ".join("%.2f" % v for v in cs))
    ft = x.std(dim=(0, 1, 3, 4))
    print("  frame std (first 6, mid 3, last 6):", " ".join("%.2f" % v for v in ft[:6]), "|", " ".join("%.2f" % v for v in ft[34:37]), "|", " ".join("%.2f" % v for v in ft[-6:]))
