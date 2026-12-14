# How far each major piece of a chunk is from each hardware limit (matmul FPU, DRAM, links), from the RA.2 measurements.
# utilization of a resource = the time that resource alone would need at its peak / the measured time of the piece.
# python3 roofline_utilization.py RA.2_rows_wd4.json RA.2_rows_dec.json > roofline_utilization_tables.md
import collections
import importlib.util
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ra1", os.path.join(here, "RA.1_roofline.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
RES = ("FPU", "DRAM", "link")


def pieces(rows, pos, layers):
    acc = collections.defaultdict(lambda: {"ms": 0.0, "mod_ms": 0.0, "FPU": 0.0, "DRAM": 0.0, "link": 0.0})
    for lab, sec, op, shape, n, ms, cores in rows:
        if lab not in layers:
            continue
        a = acc[R.module_of(sec, op)]
        a["ms"] += ms
        r = R.roofline(sec, op, shape, pos, cores)
        if r:
            a["mod_ms"] += ms
            for k in RES:
                a[k] += n * r.get(k, 0.0)
    return acc


def table(acc, total):
    print(
        "| piece | measured ms | share | matmul FPU % | DRAM % | links % | closest limit | time not covered by a model ms |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for m, a in sorted(acc.items(), key=lambda x: -x[1]["ms"]):
        if a["ms"] < 0.05:
            continue
        u = {k: 100 * a[k] / a["mod_ms"] if a["mod_ms"] > 0 else 0.0 for k in RES}
        best = max(RES, key=lambda k: u[k]) if a["mod_ms"] > 0 and max(u.values()) > 0 else "none (fixed latency)"
        print(
            f"| {m} | {a['ms']:.2f} | {100 * a['ms'] / total:.1f} % | {u['FPU']:.0f} | {u['DRAM']:.0f} | {u['link']:.0f} | "
            f"{best} {max(u.values()):.0f} % | {a['ms'] - a['mod_ms']:.2f} |"
        )


if __name__ == "__main__":
    wd, dc = (json.load(open(p)) for p in sys.argv[1:3])
    for title, rows, key, layers in (
        ("Serving path (layers 0-20)", wd, "4x2k|steady|{}", {f"L{i}" for i in range(21)}),
        ("Decoder path (layers 20-39, decoder skip off)", dc, "single|dec|{}", {f"L{i}" for i in range(20, 40)}),
    ):
        for pos in (131072, 1024000):
            acc = pieces(rows[key.format(pos)], pos, layers)
            tot = sum(a["ms"] for a in acc.values())
            mod = sum(a["mod_ms"] for a in acc.values())
            print(f"\n### {title}, position {pos}: {tot:.1f} ms a chunk ({mod:.1f} ms covered by a model)\n")
            table(acc, tot)
