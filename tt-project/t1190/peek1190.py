"""Task 1190: print shapes and a few comparisons of the saved time-embedding rows (read only)."""
import sys
import torch

R = "/home/smarton/fasth3/data/t1161"
B = f"{R}/out/lx.d/lx.d-c4-s42-blk.blocks"


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def show(name, v, depth=0):
    pad = "  " * depth
    if isinstance(v, dict):
        print(f"{pad}{name}: dict {list(v.keys())}")
        for k, x in v.items():
            show(k, x, depth + 1)
    elif isinstance(v, (list, tuple)):
        print(f"{pad}{name}: {type(v).__name__} len {len(v)}")
        for i, x in enumerate(v[:4]):
            show(f"[{i}]", x, depth + 1)
    elif torch.is_tensor(v):
        f = v.float() if v.is_floating_point() else v
        extra = f" rms {f.pow(2).mean().sqrt():.5g}" if v.is_floating_point() else f" min {v.min()} max {v.max()}"
        print(f"{pad}{name}: {tuple(v.shape)} {v.dtype}{extra}")
    else:
        print(f"{pad}{name}: {type(v).__name__} {v!r}"[:200])


def rel(x, ref):
    x, ref = x.float().flatten(), ref.float().flatten()
    return float((x - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())


ex = load(f"{B}/extras.pt")
show("extras.pt", ex)
em = load(f"{R}/out/lx.d/lx.d-embedder-t0.pt")
show("lx.d-embedder-t0.pt", em)
fx = load(f"{R}/cpu-force/force-extras.pt")
show("force-extras.pt", fx)
print("authors temb rows:")
print(fx["temb"].float()[:, :6])
print("adaln_indices unique:", torch.unique(fx["adaln_indices"]).tolist())
print("tag unique:", torch.unique(fx["tag"]).tolist() if torch.is_tensor(fx.get("tag")) else fx.get("tag"))
