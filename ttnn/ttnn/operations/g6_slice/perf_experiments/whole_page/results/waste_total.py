"""waste_total.py: per id, chip-wide extra bytes (one direction) whole-page moves vs measured ratio."""
import json, math

E = "ttnn/ttnn/operations/g6_slice/perf_experiments/whole_page/"
R = json.load(open(E + "results/whole_page_results.json"))


def total_extra(o, rows_on, col_on):
    m = [1] * (4 - len(o["out"])) + o["out"]
    pb = 4096 if "FLOAT32" in o["dtype"] else 2048
    ht, wt = math.ceil(m[2] / 32), math.ceil(m[3] / 32)
    rv, cv = m[2] - 32 * (ht - 1), m[3] - 32 * (wt - 1)
    fr = rv / 32 if rv < 32 else 1.0
    fc = 0.5 if cv <= 16 else 1.0
    nr, nc = (fr if not rows_on else 1.0), (fc if not col_on else 1.0)
    # page classes: (full row?, full col?)
    e = 0.0
    for r_last in (False, True):
        for c_last in (False, True):
            cnt = (1 if r_last else ht - 1) * (1 if c_last else wt - 1)
            b0 = (fr if r_last else 1) * (fc if c_last else 1)
            b1 = (nr if r_last else 1) * (nc if c_last else 1)
            e += cnt * (b1 - b0)
    return m[0] * m[1] * e * pb


if __name__ == "__main__":
    rows = []
    for i, o in R.items():
        for lab, ro, co, v in (
            ("ab", True, True, o["ab"]),
            ("a", True, False, o["a_only"]),
            ("b", False, True, o["b_only"]),
        ):
            if v is None or (lab == "a" and not o["b"]) or (lab == "b" and not o["a"]):
                continue
            rows.append((total_extra(o, ro, co), lab, int(i), o["mem"], o["pages"], v / o["base"], v - o["base"]))
    for x, lab, i, mem, pg, r, d in sorted(rows):
        print(
            f"{x/1024:8.1f} KB  {lab:2} {i:5} {mem:16} pages {pg:6} ratio {r:.3f}  delta {d:+7.0f} ns {'REG' if r > 1.03 else ''}"
        )
