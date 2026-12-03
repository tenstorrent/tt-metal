"""waste.py: per id, the most bytes whole-page adds on any one core (exact contiguous 110-core split) vs the
measured ratio. Mirrors the guard proposed for graduation (whole_page_extra_bytes in exp/g6_slice.py)."""
import json, math

E = "ttnn/ttnn/operations/g6_slice/perf_experiments/whole_page/"
R = json.load(open(E + "results/whole_page_results.json"))
CORES = 110


def max_extra(o, rows_on, col_on):
    m = [1] * (4 - len(o["out"])) + o["out"]
    pb = 4096 if "FLOAT32" in o["dtype"] else 2048
    ht, wt = math.ceil(m[2] / 32), math.ceil(m[3] / 32)
    rv, cv = m[2] - 32 * (ht - 1), m[3] - 32 * (wt - 1)
    total = m[0] * m[1] * ht * wt

    def page_extra(p):
        r, c = (p // wt) % ht, p % wt
        fr = rv / 32 if (r == ht - 1 and rv < 32) else 1.0
        fc = 0.5 if (c == wt - 1 and cv <= 16) else 1.0
        return ((1.0 if rows_on else fr) * (1.0 if col_on else fc) - fr * fc) * pb

    n = min(CORES, total)
    big = math.ceil(total / n)
    nbig = total - (big - 1) * n
    best, start = 0.0, 0
    for k in range(n):
        cnt = big if k < nbig else big - 1
        best = max(best, sum(page_extra(p) for p in range(start, start + cnt)))
        start += cnt
    return best


if __name__ == "__main__":
    rows = []
    for i, o in R.items():
        if "SHARD" in o["mem"] or o["mem"].endswith("D/L1") and False:
            pass
        for lab, ro, co, v in (
            ("ab", True, True, o["ab"]),
            ("a", True, False, o["a_only"]),
            ("b", False, True, o["b_only"]),
        ):
            if v is None or (lab == "a" and not o["b"]) or (lab == "b" and not o["a"]):
                continue  # a/b alone only listed where they differ from ab (the a&b cells)
            rows.append((max_extra(o, ro, co), lab, int(i), o["mem"], v / o["base"], v - o["base"]))
    for x, lab, i, mem, r, d in sorted(rows):
        print(f"{x/1024:7.2f} KB  {lab:2} {i:5} {mem:16} ratio {r:.3f}  delta {d:+7.0f} ns")
