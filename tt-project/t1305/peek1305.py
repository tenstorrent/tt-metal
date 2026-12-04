"""peek1305.py: shapes only of the CPU reference's saves (task 1296, read only) and of job 574's device stages. CPU, 2 threads."""
import glob
import sys

import numpy as np
import torch

torch.set_num_threads(2)
REF = "/home/smarton/fasth3/data/t1296/ref/ex4-158-s44"
DEV = "/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44"


def show(k, v, pad=""):
    if torch.is_tensor(v):
        print(f"{pad}{k}: tensor {tuple(v.shape)} {v.dtype}")
    elif isinstance(v, (list, tuple)):
        print(f"{pad}{k}: {type(v).__name__} len {len(v)}")
        for i, x in enumerate(v[:4]):
            show(f"[{i}]", x, pad + "  ")
    elif isinstance(v, dict):
        print(f"{pad}{k}: dict {len(v)}")
        for kk, x in list(v.items())[:40]:
            show(kk, x, pad + "  ")
    else:
        s = repr(v)
        print(f"{pad}{k}: {type(v).__name__} {s[:120]}")


which = sys.argv[1]
if which == "text":
    st = torch.load(f"{REF}/text-state.pt", map_location="cpu", weights_only=False)
    show("text-state", st)
elif which == "fwd":
    for n in ("forward00.pt", "forward01.pt"):
        st = torch.load(f"{REF}/{n}", map_location="cpu", weights_only=False)
        show(n, st)
        del st
    for p in sorted(glob.glob(f"{REF}/noise-*.pt")):
        show(p.rsplit("/", 1)[1], torch.load(p, map_location="cpu", weights_only=True))
elif which == "dev":
    for p in sorted(glob.glob(f"{DEV}.st-*.npy")) + [f"{DEV}.rows.npy", f"{DEV}.aud.npy"]:
        x = np.load(p, mmap_mode="r", allow_pickle=False)
        print(p.rsplit("/", 1)[1], x.shape, x.dtype)
