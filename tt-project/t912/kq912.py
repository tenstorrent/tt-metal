#!/usr/bin/env python3
"""t912: the compute's K/Q wait (slot 20, entered once a step) split by step class and by wait (slots 50-55 of
marks912.diff): the first step of the call's first ring iteration, the first step of a later iteration, every other
step; each into the K wait and the Q wait (the scratch reserve runs on the PACK thread, the marks on UNPACK: it is
in neither). Per case, for groups of compute cores: all, the
producer cores of a head group's K stream (their reader fetches the K/V pieces) and the consumers, a chip's cores
by math time (lightest quarter first), each chip's core with the most math, and on sol:s5l24 #891's chip classes.
usage: kq912.py <out dir> [case substring]"""
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t840"))
import reduce840 as R  # noqa: E402

FAST = {17, 21, 25, 29}  # sol:s5l24: chips whose plan_unit_tables leaves by the static-split exit
IMP = set(range(0, 32, 4))  # sol:s5l24: chips that import swapped row blocks
STEPS = ["call's first step", "later iteration's first step", "other steps"]
WAITS = ["K wait", "Q wait"]
ROWS = [("whole K/Q wait (20)", [20])]
ROWS += [(f"{STEPS[c]}: {WAITS[w]} ({50 + 2 * c + w})", [50 + 2 * c + w]) for c in range(3) for w in range(2)]
ROWS += [(f"{STEPS[c]}, K + Q", [50 + 2 * c + w for w in range(2)]) for c in range(3)]
ROWS += [(f"{WAITS[w]}, all steps", [50 + 2 * c + w for c in range(3)]) for w in range(2)]
ROWS += [("6 parts summed", list(range(50, 56))), ("math (21-26)", list(range(21, 27))), ("pop K/V (17)", [17])]
# The same core's reader (sparse_ring_reader.cpp), for what the K wait waits on.
RROWS = [("reader: wait for the ring shard (16)", [16]), ("reader: unit-table wait (29)", [29])]
RROWS += [("reader: Q push (17)", [17]), ("reader: mask read + step plan (19, 20)", [19, 20])]
RROWS += [("reader: K/V stream, whole (21)", [21]), ("reader: producer's DRAM fetch (23)", [23])]
RROWS += [("reader: producer waits for credits (24)", [24]), ("reader: producer's multicast (25)", [25])]
RROWS += [("reader: consumer waits for delivery (26)", [26]), ("reader: K/V page reserve + grant (22, 31)", [22, 31])]


def cores(out_dir, sub):
    """-> {case: [core]}, core = {"dev", "producer", "ms": {slot: ms a call}, "n": {slot: times a call}, "rms": its reader's ms}"""
    out = defaultdict(list)
    for path, order in R.sessions(out_dir):
        freq, chips = R.load(path)
        typed = any(r["slots"].get(33, (0, 0))[1] for ls in chips.values() for l in ls for r in l["cores"].values())
        for dev, launches in sorted(chips.items()):
            for case, ls in R.assign(order, launches, typed).items():
                if sub not in case or len(ls) < 3:
                    continue
                per = {"compute": defaultdict(list), "reader": defaultdict(list)}
                for l in ls[-3:]:
                    for key, r in l["cores"].items():
                        k = R.kind_of(key, r)
                        if k in per:
                            per[k][key[:2]].append(r)
                for xy, rs in per["compute"].items():
                    slots = set().union(*(r["slots"] for r in rs))
                    rd = per["reader"].get(xy, [])
                    out[case].append({
                        "dev": dev,
                        "producer": any(r["slots"].get(23, (0, 0))[0] for r in rd),
                        "rms": {s: st.mean(r["slots"].get(s, (0, 0))[1] for r in rd) / (freq * 1e3) for s in range(16, 32) if rd},
                        "rn": {s: st.mean(r["slots"].get(s, (0, 0))[0] for r in rd) for s in range(16, 32) if rd},
                        "ms": {s: st.mean(r["slots"].get(s, (0, 0))[1] for r in rs) / (freq * 1e3) for s in slots},
                        "n": {s: st.mean(r["slots"].get(s, (0, 0))[0] for r in rs) for s in slots},
                    })  # fmt: skip
    return out


def main(out_dir, sub=""):
    for case, cs in cores(out_dir, sub).items():
        math = lambda c: sum(c["ms"].get(s, 0.0) for s in range(21, 27))  # noqa: E731
        groups = {"all": cs, "producers": [c for c in cs if c["producer"]], "consumers": [c for c in cs if not c["producer"]]}
        by_chip = defaultdict(list)
        for c in cs:
            by_chip[c["dev"]].append(c)
        for i in range(4):
            groups[f"math q{i + 1}"] = [
                c for v in by_chip.values() for c in sorted(v, key=math)[i * len(v) // 4 : (i + 1) * len(v) // 4]
            ]
        groups["chip's heaviest"] = [max(v, key=math) for v in by_chip.values()]
        if "sol:s5l24" in case:
            groups["import"] = [c for c in cs if c["dev"] in IMP]
            groups["static exit"] = [c for c in cs if c["dev"] in FAST]
            groups["other chips"] = [c for c in cs if c["dev"] not in IMP | FAST]
        groups = {g: v for g, v in groups.items() if v}
        print(f"== {case}: {len(by_chip)} chips, {len(cs)} compute cores, {len(groups.get('producers', []))} producers")
        for field, what, fmt in (("ms", "ms a call", "%12.3f"), ("n", "times entered a call", "%12.1f")):
            print(f"{what:<44}" + "".join(f"{g:>12}" for g in groups))
            for name, slots, f in [(n, s, field) for n, s in ROWS] + [(n, s, "r" + field) for n, s in RROWS]:
                print(f"{name:<44}" + "".join(fmt % st.mean(sum(c[f].get(s, 0.0) for s in slots) for c in v) for v in groups.values()))
            print(f"{'cores':<44}" + "".join(f"{len(v):>12}" for v in groups.values()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
