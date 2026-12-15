"""task 1870: where the device's prompt rows (device job 383's dump, the first 2293 rows of prompt-embeds-v0.npy) differ
from this rig's own CPU text rows (seed/text-state.pt): per-row cos by token tag and by row range. CPU only, 2 threads,
read-only but for its one json. Run on the CPU box with the rig's venv:  promptrows1870.py <rig folder> <out.json>"""
import hashlib
import json
import sys
from pathlib import Path

T, dest = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(T / "src-flash/repo/src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
state = torch.load(T / "seed/text-state.pt", weights_only=False)
values = state["values"] if isinstance(state, dict) and "values" in state else state
tags = np.load(T / "dump-p1/text-token-tags.npy")
n = int(tags.shape[0])
dump = np.load(T / "dump-p1/prompt-embeds-v0.npy", mmap_mode="r")
dev = torch.from_numpy(np.ascontiguousarray(dump.reshape(-1, dump.shape[-1])[:n])).double()
found = {k: (list(v.shape), str(v.dtype)) for k, v in values.items() if torch.is_tensor(v)}
own_key = [k for k, v in values.items() if torch.is_tensor(v) and v.shape[-1] == dev.shape[-1] and v.numel() == dev.numel()]
record = {"tensors in the text state": found, "own key": own_key, "rows": n,
          "text-state.pt file_sha256": hashlib.sha256((T / "seed/text-state.pt").read_bytes()).hexdigest(),
          "prompt-embeds-v0.npy file_sha256": hashlib.sha256((T / "dump-p1/prompt-embeds-v0.npy").read_bytes()).hexdigest()}
if len(own_key) != 1:
    dest.write_text(json.dumps(record, indent=1) + "\n")
    raise SystemExit(f"no single tensor of {n} x {dev.shape[-1]} in the text state: {found}")
own = values[own_key[0]].detach().double().reshape(n, -1)
diff = dev - own
cos_row = (dev * own).sum(1) / (dev.norm(dim=1) * own.norm(dim=1)).clamp_min(1e-30)
rel_row = diff.norm(dim=1) / own.norm(dim=1).clamp_min(1e-30)
record["all rows"] = {"rel_rms": float(diff.norm() / own.norm()), "cos": float((dev * own).sum() / (dev.norm() * own.norm())),
                      "per row cos": {"median": float(cos_row.median()), "min": float(cos_row.min()),
                                      "p05": float(cos_row.quantile(0.05)), "p25": float(cos_row.quantile(0.25))}}


def part(mask):
    m = torch.from_numpy(np.asarray(mask))
    d, o, v = diff[m], own[m], dev[m]
    c = cos_row[m]
    return {"rows": int(m.sum()), "first row": int(np.flatnonzero(mask)[0]), "last row": int(np.flatnonzero(mask)[-1]),
            "rel_rms": float(d.norm() / o.norm()), "cos": float((v * o).sum() / (v.norm() * o.norm())),
            "per row cos median": float(c.median()), "per row cos min": float(c.min()),
            "rows with cos under 0.99": int((c < 0.99).sum()), "rows with cos under 0.9": int((c < 0.9).sum()),
            "own row norm median": float(o.norm(dim=1).median()), "own row norm max": float(o.norm(dim=1).max()),
            "share of the squared difference": float(d.pow(2).sum() / diff.pow(2).sum())}


record["by token tag"] = {str(int(t)): part(tags == t) for t in np.unique(tags)}
edges = [0, 1, 8, 64, 256, 512, 1024, 1536, 2048, n]
record["by row range"] = {f"{a_}-{b_ - 1}": part((np.arange(n) >= a_) & (np.arange(n) < b_)) for a_, b_ in zip(edges, edges[1:]) if b_ > a_}
low = torch.nonzero(cos_row < 0.9).flatten().tolist()
record["rows with cos under 0.9"] = {"count": len(low), "first 40": low[:40], "last 10": low[-10:]}
worst = torch.argsort(diff.pow(2).sum(1), descending=True)[:10].tolist()
record["10 rows with the largest squared difference"] = [
    {"row": r, "tag": int(tags[r]), "cos": float(cos_row[r]), "rel": float(rel_row[r]), "own norm": float(own[r].norm()),
     "share": float(diff[r].pow(2).sum() / diff.pow(2).sum())} for r in worst]
dest.write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps({k: record[k] for k in ("own key", "all rows", "by token tag", "rows with cos under 0.9")})[:3000])
print(json.dumps(record["by row range"])[:3500])
print(json.dumps(record["10 rows with the largest squared difference"])[:1800])
