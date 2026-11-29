import re, sys
S = "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad"
LINK = {"8x4": 200e3, "carve": 200e3, "stage": 150e3}  # egress bytes/us: 8 links x 25 GB/s (stage: about 6)
rows = []
for mesh in ("8x4", "carve", "stage"):
    try:
        txt = open(f"{S}/matrix_{mesh}.txt").read().splitlines()
    except FileNotFoundError:
        continue
    cur = {}
    for l in txt:
        m = re.search(r"ROWS rest_out_max (\d+) rest_in_max (\d+) prefix_out_max (\d+) prefix_in_max (\d+) page (\d+)", l)
        if m:
            cur.update(rest_out=int(m[1]), rest_in=int(m[2]), pre_out=int(m[3]), pre_in=int(m[4]), page=int(m[5]))
        m = re.search(r"REST alone: ([\d.]+)", l)
        if m:
            cur["rest"] = float(m[1])
        m = re.search(r"shared layer: ([\d.]+)", l)
        if m:
            cur["shared_layer"] = float(m[1])
        m = re.match(r"(L\d+)_c(\d+): grid", l)
        if m:
            cur.update(layer=m[1], cache=int(m[2]))
        if "split cur" in l:
            for k, v in re.findall(r"(\w+)\s+([\d.]+)(?= \||\s+us)", l.split(":", 1)[1]):
                cur[k] = float(v)
            cur["mesh"] = mesh
            rows.append(cur)
            cur = {}
cols = ["mesh", "layer", "cache", "sdpa", "pre_x", "corun_x", "full_contention", "full_bound", "full_margin", "rest",
        "pre", "corun", "shared_contention", "shared_bound", "shared_margin", "rest_out", "rest_link_us", "pre_out",
        "pre_link_us", "shared_layer"]
with open(f"{S}/dispatch_sdpa_matrix.csv", "w") as f:
    f.write(",".join(cols) + "\n")
    for r in rows:
        lb = LINK[r["mesh"]]
        r["full_contention"] = r["corun_x"] - max(r["sdpa"], r["pre_x"])
        r["full_bound"] = "SDPA" if r["sdpa"] >= r["pre_x"] else "dispatch"
        r["full_margin"] = r["sdpa"] - r["pre_x"]
        r["shared_contention"] = r["corun"] - max(r["sdpa"], r["pre"])
        r["shared_bound"] = "SDPA" if r["sdpa"] >= r["pre"] else "dispatch"
        r["shared_margin"] = r["sdpa"] - r["pre"]
        r["rest_link_us"] = r["rest_out"] * r["page"] / lb
        r["pre_link_us"] = r["pre_out"] * r["page"] / lb
        f.write(",".join(f"{r[c]:.1f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
print(open(f"{S}/dispatch_sdpa_matrix.csv").read())
