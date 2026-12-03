"""Read-only: what the saved device files of jobs 301 and 335 hold about the time embedding (task #1202 step 2)."""
import torch

def show(name, value, depth=0):
    pad = "  " * depth
    if isinstance(value, torch.Tensor):
        print(f"{pad}{name}: tensor {tuple(value.shape)} {value.dtype}")
    elif isinstance(value, dict):
        print(f"{pad}{name}: dict {len(value)}")
        for key, item in list(value.items())[:40]:
            show(key, item, depth + 1)
    elif isinstance(value, (list, tuple)):
        print(f"{pad}{name}: {type(value).__name__} {len(value)}")
        for i, item in enumerate(value[:6]):
            show(i, item, depth + 1)
    else:
        print(f"{pad}{name}: {value!r}"[:200])

for path in (
    "/home/smarton/fasth3/data/t1161/out/lx.d/lx.d-embedder-t0.pt",
    "/home/smarton/fasth3/data/t1161/out/lx.d/lx.d-c4-s42-blk.blocks/extras.pt",
    "/home/smarton/fasth3/data/t1189/out/lx.d/lx.d-c4-s42-blkon.blocks/extras.pt",
):
    print("==", path)
    show("file", torch.load(path, weights_only=True, map_location="cpu"))
