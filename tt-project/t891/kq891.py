#!/usr/bin/env python3
"""t891: is the compute's K/Q wait (slot 20, entered once a step) cores idling behind a slower core of their K stream?
Per compute core of one case: math time (slots 21-26), K/Q wait (20), pop K/V (17), member tables (32), and the same
core's reader (role, consumer wait 26, credit wait 24, reserve 22). Prints, per chip class, how the K/Q wait moves
with the math time across the cores of a chip.
usage: kq891.py <out dir> [case substring]"""
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t840"))
import reduce840 as R  # noqa: E402

FAST = {17, 21, 25, 29}  # chips whose plan_unit_tables leaves by the static-split exit on sol:s5l24
IMP = set(range(0, 32, 4))  # chips that import swapped row blocks


def fit(xs, ys):
    """-> slope, correlation"""
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return (sxy / sxx if sxx else 0.0), (sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0)


def main(out_dir, sub="sol:s5l24"):
    chips_rows = {}
    for path, order in R.sessions(out_dir):
        freq, chips = R.load(path)
        ms = lambda cyc: cyc / (freq * 1e3)  # noqa: E731
        typed = any(r["slots"].get(33, (0, 0))[1] for ls in chips.values() for l in ls for r in l["cores"].values())
        for dev, launches in sorted(chips.items()):
            for case, ls in R.assign(order, launches, typed).items():
                if sub not in case or not ls or len(ls) < 3:
                    continue
                per = {"compute": defaultdict(list), "reader": defaultdict(list)}
                for l in ls[-3:]:
                    for key, r in l["cores"].items():
                        k = R.kind_of(key, r)
                        if k in per:
                            per[k][key[:2]].append(r)
                rows = []
                for xy, rs in per["compute"].items():
                    g = lambda s, rs=rs: st.mean(ms(r["slots"].get(s, (0, 0))[1]) for r in rs)  # noqa: E731
                    rd = per["reader"].get(xy, [])
                    h = lambda s, i=1: st.mean((ms(r["slots"].get(s, (0, 0))[1]) if i else r["slots"].get(s, (0, 0))[0]) for r in rd) if rd else 0.0  # noqa: E731,E501
                    rows.append({
                        "math": sum(g(s) for s in range(21, 27)), "kq": g(20), "pop": g(17), "tbl": g(32),
                        "plan": g(16), "life": st.mean(ms(r["kern"]) for r in rs),
                        "producer": h(23, 0) > 0, "cw": h(26), "cr": h(24), "rs": h(22),
                    })  # fmt: skip
                chips_rows[dev] = rows
    print(f"{sub}: {len(chips_rows)} chips, {sum(len(v) for v in chips_rows.values())} compute cores; ms a call")
    classes = {"import (8)": IMP, "static exit (4)": FAST, "other (20)": set(range(32)) - IMP - FAST, "all": set(range(32))}
    print(f"{'chips':<16}{'math':>7}{'sd':>7}{'K/Q':>7}{'sd':>7}{'slope':>7}{'corr':>7}{'busy sd':>8}"
          f"{'K/Q prod':>9}{'K/Q cons':>9}{'prod/chip':>10}{'cw cons':>8}{'cr prod':>8}{'rs prod':>8}")  # fmt: skip
    for name, ids in classes.items():
        acc = defaultdict(list)
        for dev, rows in chips_rows.items():
            if dev not in ids or len(rows) < 3:
                continue
            math = [r["math"] for r in rows]
            kq = [r["kq"] for r in rows]
            slope, corr = fit(math, kq)
            prod = [r for r in rows if r["producer"]]
            cons = [r for r in rows if not r["producer"]]
            acc["math"].append(st.mean(math))
            acc["math_sd"].append(st.pstdev(math))
            acc["kq"].append(st.mean(kq))
            acc["kq_sd"].append(st.pstdev(kq))
            acc["slope"].append(slope)
            acc["corr"].append(corr)
            acc["busy_sd"].append(st.pstdev([r["math"] + r["kq"] + r["pop"] + r["tbl"] for r in rows]))
            acc["kq_prod"].append(st.mean(r["kq"] for r in prod) if prod else 0.0)
            acc["kq_cons"].append(st.mean(r["kq"] for r in cons) if cons else 0.0)
            acc["n_prod"].append(len(prod))
            acc["cw"].append(st.mean(r["cw"] for r in cons) if cons else 0.0)
            acc["cr"].append(st.mean(r["cr"] for r in prod) if prod else 0.0)
            acc["rs"].append(st.mean(r["rs"] for r in prod) if prod else 0.0)
        m = {k: st.mean(v) for k, v in acc.items()}
        if not m:
            continue
        print(f"{name:<16}{m['math']:7.3f}{m['math_sd']:7.3f}{m['kq']:7.3f}{m['kq_sd']:7.3f}{m['slope']:7.2f}"
              f"{m['corr']:7.2f}{m['busy_sd']:8.3f}{m['kq_prod']:9.3f}{m['kq_cons']:9.3f}{m['n_prod']:10.1f}"
              f"{m['cw']:8.3f}{m['cr']:8.3f}{m['rs']:8.3f}")  # fmt: skip
    # the K/Q wait by math-time quartile of a chip's cores (lightest quarter first)
    q = [[] for _ in range(4)]
    for rows in chips_rows.values():
        srt = sorted(rows, key=lambda r: r["math"])
        n = len(srt)
        for i in range(4):
            part = srt[i * n // 4 : (i + 1) * n // 4]
            if part:
                q[i].append((st.mean(r["math"] for r in part), st.mean(r["kq"] for r in part), st.mean(r["life"] for r in part)))
    for i, v in enumerate(q):
        if v:
            print(f"cores by math time, quarter {i + 1}: math {st.mean(a for a, _, _ in v):.3f}  K/Q wait "
                  f"{st.mean(b for _, b, _ in v):.3f}  kernel {st.mean(c for _, _, c in v):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
