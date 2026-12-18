import json
import sys
from collections import defaultdict

src_name, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(path)]
items = [(r, k) for r in rows if r["status"] == "built" for k in r["kernels"] if k["source"].endswith(src_name)]
values = defaultdict(set)
for _, k in items:
    for a, v in k["ct_args"].items():
        values[a].add(v)
flags = {a for a, vs in values.items() if vs <= {0, 1}}


def key(k):
    return json.dumps(
        [
            sorted(k["defines"].items()),
            sorted((a, v) for a, v in k["ct_args"].items() if a in flags),
            json.dumps(k["hw"], sort_keys=True),
            sorted((d["accessor"], d["endpoint"], d.get("format")) for d in k["dfbs"]),
        ]
    )


def cost(k):
    c = k["ct_args"]
    return (
        c["batch"]
        * c["num_blocks_h_dim"]
        * c["num_blocks_w_dim"]
        * c["num_blocks_inner_dim"]
        * c["in0_block_num_tiles"]
        * c["in1_block_w"]
    )


best = {}
for r, k in items:
    kk = key(k)
    if kk not in best or cost(k) < cost(best[kk][1]):
        best[kk] = (r, k)
with open(out, "w") as f:
    for i, (kk, (r, k)) in enumerate(sorted(best.items(), key=lambda x: cost(x[1][1]))):
        f.write(
            json.dumps(
                {
                    "class": i,
                    "shape_idx": r["shape_idx"],
                    "knob_idx": r["knob_idx"],
                    "candidate": r["candidate"],
                    "shape": r["shape"],
                    "cost": cost(k),
                    "defines": k["defines"],
                }
            )
            + "\n"
        )
print(len(best), "classes;", "costs", sorted(cost(k) for _, k in best.values())[::10])
