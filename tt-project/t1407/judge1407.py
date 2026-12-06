#!/usr/bin/env python3
"""Task 1407: the rule's hedgehog lines (a1, a2, c, d, e) per arm over a chosen set of seeds, from rows/table.json.

  judge1407.py TABLE.json SEEDS(e.g. 42,43) ARM=REF ...

Same line definitions as RULE-NEARCOPY.txt; prints one row an arm with arm/one-pass means and holds or MISS.
"""
import json
import sys


def main():
    t = json.load(open(sys.argv[1]))["clips"]
    seeds = [int(s) for s in sys.argv[2].split(",")]
    for spec in sys.argv[3:]:
        arm, ref = spec.split("=")
        a = [t.get(f"mys-ex4-10-{arm}-s{s}") for s in seeds]
        r = [t.get(f"mys-ex4-10-{ref}-s{s}") for s in seeds]
        if None in a or None in r:
            print(f"{arm} vs {ref} seeds {seeds}: cannot be decided (a clip is missing)")
            continue
        if any(x["noise"] != y["noise"] for x, y in zip(a, r)):
            print(f"{arm} vs {ref} seeds {seeds}: cannot be decided (unequal noise)")
            continue
        mean = lambda xs, k: sum(x[k] for x in xs) / len(xs)
        out, miss = [], []
        a1 = all(x["near25"] - y["near25"] <= 1.0 for x, y in zip(a, r))
        out.append("a1 near25 " + " ".join(f"s{s} {x['near25']:.1f}/{y['near25']:.1f}" for s, x, y in zip(seeds, a, r)))
        a2n = all(x["near15"] - y["near15"] <= 1.0 for x, y in zip(a, r))
        a2b = all(x["bar3"] for x, y in zip(a, r) if y["bar3"])
        out.append("a2 near15 " + " ".join(f"s{s} {x['near15']:.1f}/{y['near15']:.1f}" for s, x, y in zip(seeds, a, r))
                   + " mod-3 low phase " + " ".join(
                       f"s{s} {min(x['ph3']):.2f}/{min(y['ph3']):.2f}{'' if y['bar3'] else ' (bar not applied: one pass misses it)'}"
                       for s, x, y in zip(seeds, a, r)))
        if not a1:
            miss.append("a1")
        if not (a2n and a2b):
            miss.append("a2")
        for k, lab in (("fur_flicker", "c fur"), ("text", "c text"), ("leaves", "c leaves")):
            am, rm = mean(a, k), mean(r, k)
            ok = am < rm * 1.03
            out.append(f"{lab} {am:.3f}/{rm:.3f}")
            if not ok:
                miss.append(lab)
        am, rm = mean(a, "kept"), mean(r, "kept")
        out.append(f"d kept_min {am:.4f}/{rm:.4f}")
        if am < rm - 0.005:
            miss.append("d")
        am, rm = mean(a, "luma120"), mean(r, "luma120")
        out.append(f"e luma120 {am:.2f}/{rm:.2f}")
        if am < rm - 2:
            miss.append("e")
        print(f"{arm} vs {ref} seeds {seeds}: " + "; ".join(out) + " => " + ("MISS: " + ", ".join(miss) if miss else "every hedgehog line holds"))


if __name__ == "__main__":
    main()
