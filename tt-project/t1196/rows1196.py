"""Task 1196: what the arms' rows say without the model (torch only, no forward).

  python -I rows1196.py     writes /home/smarton/fasth3/data/t1196/cpu-left/rows.json

forward1: task 1161's whole-forward figure per arm (post1161.py forward1: forward 1's update of the rows against the
authors' r3, rms of the difference over the rms of r3's update), and job 274's as a check of this copy (0.2351 video,
0.0803 audio: BLOCKS.txt, the row with the authors' embeddings). same_as_274: whether arm 0's rows equal job 274's file by file. from_arm0: how far each other arm's rows
are from arm 0's (rms of the difference over the rms of arm 0's), block outputs and the forward's output."""
import json
from pathlib import Path

import torch

D, R, W = Path("/home/smarton/fasth3/data/t1124"), Path("/home/smarton/fasth3/data/t1161"), Path("/home/smarton/fasth3/data/t1196")
ARMS = ("arm0", "arm1", "arm2", "arm3")


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def load(p):
    return torch.load(p, weights_only=True)


def forward1(stem):
    f0, f1 = (load(D / f"ref-r3/forward0{i}.pt") for i in (0, 1))
    out = {}
    for key, name, width in (("x", ".fwd.pt", 96), ("xa", ".afwd.pt", 32)):
        a, b = (f[key].double().reshape(-1, width) for f in (f0, f1))
        ours = load(stem.with_name(stem.name + name))[0].double().reshape(-1, width)[: a.shape[0]]
        out["video" if key == "x" else "audio"] = rel(ours - a, b - a)
    return out


stem274 = R / "out/lx.d/lx.d-c4-s42-blk"
stems = {arm: W / f"out/lx.d/lx.d-c4-s42-{arm}" for arm in ARMS}
have = [arm for arm in ARMS if stems[arm].with_name(stems[arm].name + ".fwd.pt").exists()]
out = {"arms_with_rows": have, "forward1": {"job274": forward1(stem274)}, "same_as_274": None, "from_arm0": {}}
for arm in have:
    out["forward1"][arm] = forward1(stems[arm])
if "arm0" in have:
    d0, d274 = (Path(str(s) + ".blocks") for s in (stems["arm0"], stem274))
    differ, n = {}, 0
    for p in sorted(d274.glob("*.pt")):
        q = d0 / p.name
        if not q.exists():
            differ[p.name] = "not in arm 0"
            continue
        a, b = load(q), load(p)
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            continue
        n += 1
        if a.shape != b.shape:
            differ[p.name] = f"shape {list(a.shape)} against {list(b.shape)}"
        elif not torch.equal(a.float(), b.float()):
            differ[p.name] = rel(a.float(), b.float())
    for name in (".fwd.pt", ".afwd.pt"):  # a list: the rows after each of the 4 forwards
        a, b = (torch.stack(load(Path(str(s) + name))) for s in (stems["arm0"], stem274))
        n += 1
        if not torch.equal(a.float(), b.float()):
            differ[name] = rel(a.float(), b.float())
    out["same_as_274"] = {"files": n, "equal": n - len(differ), "differ": differ}
    for arm in have[1:] if have[0] == "arm0" else []:
        d = Path(str(stems[arm]) + ".blocks")
        row = {}
        for k in range(50):
            p, q = d / f"b{k:02d}.pt", d0 / f"b{k:02d}.pt"
            if p.exists() and q.exists():
                row[f"b{k:02d}"] = rel(load(p).float(), load(q).float())
        for name in (".fwd.pt", ".afwd.pt"):  # forward 1's rows only
            row[name] = rel(load(Path(str(stems[arm]) + name))[0].float(), load(Path(str(stems["arm0"]) + name))[0].float())
        out["from_arm0"][arm] = row
(W / "cpu-left").mkdir(parents=True, exist_ok=True)
(W / "cpu-left/rows.json.tmp").write_text(json.dumps(out, indent=1) + "\n")
(W / "cpu-left/rows.json.tmp").rename(W / "cpu-left/rows.json")
print(json.dumps({k: out[k] for k in ("arms_with_rows", "forward1", "same_as_274")}, indent=1))
print({arm: {k: round(v, 5) for k, v in row.items() if k in ("b00", "b36", "b49", ".fwd.pt", ".afwd.pt")} for arm, row in out["from_arm0"].items()})
