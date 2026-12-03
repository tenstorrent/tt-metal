# t1189: how far the fix moves the device's rows after each block of forward 1 (text clip), beside task 1161's drift
# of the fix-off rows from the authors' rows. The authors' rows themselves are not on disk, so the fix-on drift is
# only bounded: |off - moved| <= on <= off + moved (triangle inequality), all three in units of the authors' rms.
import json, sys, torch
off_dir, on_dir, force_json, extras, out = sys.argv[1:6]
rep = json.load(open(force_json))
tag = torch.load(extras, map_location="cpu", weights_only=True)["tag"]
every = 4
kinds = ("video", "audio")
lines = []
for k in range(50):
    a = torch.load(f"{off_dir}/b{k:02d}.pt", map_location="cpu", weights_only=True).double()[::every]
    b = torch.load(f"{on_dir}/b{k:02d}.pt", map_location="cpu", weights_only=True).double()[::every]
    row = {"block": k + 1}
    for i, kind in enumerate(kinds):
        m = tag[::every] == i
        bu = rep["blocks"][k]["built_up"][kind]
        moved = float((b[m] - a[m]).pow(2).mean().sqrt() / bu["rms"])
        row[kind] = {"off": bu["rel"], "moved": moved, "low": abs(bu["rel"] - moved), "high": bu["rel"] + moved}
    lines.append(row)
    print(json.dumps(row), flush=True)
json.dump(lines, open(out, "w"), indent=1)
