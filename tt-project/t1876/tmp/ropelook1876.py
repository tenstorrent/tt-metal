# task 1876: shapes of the rope tables kept on both sides (device block00.in.rope_cos/sin, authors' rope.0/rope.1)
import sys, torch
torch.set_num_threads(2)
for p in sys.argv[1:]:
    o = torch.load(p, map_location="cpu")
    if isinstance(o, dict):
        print(p, {k: (tuple(v.shape), str(v.dtype), float(v.float().abs().mean())) if hasattr(v, "shape") else type(v).__name__ for k, v in o.items()})
    else:
        print(p, type(o).__name__, getattr(o, "shape", None))
