# host: the cheap depth cap (order choice only): among the two orders' rule trees, those with depth <= D, fewest edges
# (hash tie); else the shallower. vs today. Busiest link (pair, ideal split), link-rows, depth histogram.
import sys
from collections import Counter

sys.path.insert(
    0,
    "/data/pjosipovic/.claude-tmp/claude-4237/-home-pjosipovic-tt-metal/0e40185b-c4b7-4c69-ae99-34ac72f9da1a/scratchpad",
)
from kvd_tree_balance import Mesh, load_rows, us_pair, KNUTH


def run(label, path, mesh, Ds):
    gs, ocs, ms, _ = load_rows(path, mesh)
    for D in [None] + Ds:
        load, dh = Counter(), Counter()
        for g, oc, m in zip(gs, ocs, ms):
            _, trees, o = mesh.rule_tree(oc, m, g)
            if D is not None:
                ob = ((g * KNUTH) & 0xFFFFFFFF) >> 31 & 1
                ok = [i for i in (0, 1) if trees[i][1] <= D]
                if ok:
                    mn = min(len(trees[i][0]) for i in ok)
                    ok = [i for i in ok if len(trees[i][0]) == mn]
                    o = ok[0] if len(ok) == 1 else ob
                else:
                    o = min((0, 1), key=lambda i: (trees[i][1], len(trees[i][0])))
            e, d = trees[o]
            for x in e:
                load[x] += 1
            dh[d] += 1
        t = sum(load.values())
        print(
            f"{label:26s} D={str(D):4s} busiest {us_pair(max(load.values())):5.0f} us  link-rows {t:8d}  depths {dict(sorted(dh.items()))}"
        )


Dd = "/data/pjosipovic/kvd_topk"
run("L42 512K 8x4", f"{Dd}/topk_L42_c512000.pt", Mesh(8, 4, True, True, 0), [7, 6, 5])
run("L58 512K 8x4", f"{Dd}/topk_L58_c512000.pt", Mesh(8, 4, True, True, 0), [7, 6, 5])
for name, wx, wy in (("stage X LINE,Y RING", False, True), ("stage X RING,Y LINE", True, False)):
    run("L42 4x4 " + name, f"{Dd}/topk_L42_c512000_4x4.pt", Mesh(4, 4, wx, wy, 1), [5, 4])
