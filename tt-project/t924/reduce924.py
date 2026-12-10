"""t924: the CPU reference of ref924.py (4.2 GB) reduced for the copy to a lane: a fixed seeded sample of an
eighth of the tokens of every layer (idx.pt, clip order), all globals, all pixels; float16 where the values fit.
Usage: reduce924.py <ref dir> <out dir>"""
import json
import shutil
import sys
from pathlib import Path

import torch

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((src / "meta.json").read_text())
count = meta["crop"][0] * meta["crop"][1] * meta["crop"][2]
index = torch.randperm(count, generator=torch.Generator().manual_seed(924))[: count // 8].sort().values
torch.save(index, out / "idx.pt")


def small(t):
    t = t.float()
    return t.half() if float(t.abs().max()) < 6.0e4 else t


kept = {}
for path in sorted(src.glob("layer*.pt")):
    ref = torch.load(path)
    assert ref["x"].shape[0] == count, (path.name, ref["x"].shape)
    x, g = small(ref["x"][index]), small(ref["g"])
    torch.save({"x": x, "g": g}, out / path.name)
    kept[path.name] = [str(x.dtype), str(g.dtype), float(ref["x"].abs().max())]
torch.save(small(torch.load(src / "pixels.pt")), out / "pixels.pt")
meta["reduced"] = {"tokens": int(index.numel()), "of": count, "seed": 924, "layers": kept}
(out / "meta.json").write_text(json.dumps(meta))
shutil.copy(src / "done", out / "done")
print(f"reduced {len(kept)} layers to {index.numel()} of {count} tokens in {out}")
