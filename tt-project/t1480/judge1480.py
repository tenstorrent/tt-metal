#!/usr/bin/env python3
"""Task 1480: the rows and the outcome line of each seed by Addendum 14 of
/home/smarton/fasth3/private/head-dip/RULE.txt, from rows1480.json of look1480.py. Run only after the crops were
opened. CPU, seconds.

  judge1480.py <rows1480.json>

Base check: the unchanged clip draws the start noise of job 706 (serving's draw) and reads D within 3 px of the known
value (13 px at seed 44, 9 px at seed 43). Lines, on the four changed clips of a seed: 'comes and goes' when they
hold both a D under 3 px and a D of 6 px or more; 'fixed' when all four read within 3 px of the unchanged clip's D;
anything else, a seed with fewer than four changed clips, or a seed whose export and lossless rows fall on different
lines: 'as measured, no verdict'.
"""
import json
import sys

KNOWN = {44: {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018", "refine": "fb451f5d4df5f55f", "D": 13},
         43: {"video": "43ac775f2b95f8c3", "audio": "42c49f4b98ad97d3", "refine": "61db3bc2f34cd813", "D": 9}}  # fmt: skip
CELLS = ("p1a", "p1b", "p3a", "p3b")


def line(base, ds):
    if len(ds) < 4:
        return "as measured, no verdict (fewer than 4 changed clips)"
    if min(ds) < 3 and max(ds) >= 6:
        return "comes and goes"
    if all(abs(d - base) <= 3 for d in ds):
        return "fixed"
    return "as measured, no verdict"


def main():
    rows = json.load(open(sys.argv[1]))
    out = {}
    for seed, known in KNOWN.items():
        b = rows.get(f"s{seed}-base")
        if not b:
            print(f"seed {seed}: no unchanged clip kept: no row")
            continue
        first = (b.get("noise_sha256") or [{}])[0]
        same = first.get("video") == known["video"] and first.get("audio") == known["audio"]
        ok = same and abs(b["export"]["D"] - known["D"]) <= 3 and not b.get("start_noise_change")
        print(f"seed {seed} unchanged: D export {b['export']['D']} lossless {b['lossless']['D']} (known {known['D']}); "
              f"start noise {'as job 706' if same else 'NOT as job 706: ' + json.dumps(first)}; base check {'met' if ok else 'NOT MET'}")  # fmt: skip
        print(f"  dy 1..12 export {b['export']['dy_1_12']}")
        de, dl = [], []
        for c in CELLS:
            r = rows.get(f"s{seed}-{c}")
            if not r:
                print(f"  {c}: not kept")
                continue
            ch = r.get("start_noise_change") or {}
            sec = (r.get("noise_sha256") or [{}, {}])
            e = ch.get("e") or 0
            bad = [w for w, v in (
                ("the unchanged draw is not job 706's", ch.get("video_unchanged") != known["video"]),
                ("the start noise is not changed", sec[0].get("video") in (None, known["video"])),
                ("the sound start noise differs", sec[0].get("audio") != known["audio"]),
                ("the refine draw differs", len(sec) < 2 or sec[1].get("video") != known["refine"]),
                ("the size of the change is off", e not in (0.01, 0.03) or abs((ch.get("corr") or 0) - (1 + e * e) ** -0.5) > 1e-4),
                ("the driver warned", bool(r.get("warnings")))) if v]  # fmt: skip
            if bad:  # a clip whose change is not the addendum's counts as not kept
                print(f"  {c}: NOT COUNTED ({'; '.join(bad)}); D export {r['export']['D']} lossless {r['lossless']['D']}; {json.dumps(ch)} {json.dumps(sec)}")
                continue
            de.append(r["export"]["D"])
            dl.append(r["lossless"]["D"])
            print(f"  {c}: D export {r['export']['D']} lossless {r['lossless']['D']}; e {ch.get('e')} g seed {ch.get('g_seed')} "
                  f"corr {ch.get('corr')} std {ch.get('std')} -> {ch.get('std_changed')}; unchanged draw {ch.get('video_unchanged')} "
                  f"changed {sec[0].get('video')} sound {sec[0].get('audio')} refine {sec[1].get('video') if len(sec) > 1 else None}; "
                  f"dy 1..8 export {r['export']['dy_1_12'][:8]}; warnings {r.get('warnings')}")  # fmt: skip
        le, ll = line(b["export"]["D"], de), line(b["lossless"]["D"], dl)
        verdict = le if le == ll else f"as measured, no verdict (export: {le}; lossless: {ll})"
        if not ok:
            verdict = "no verdict: the base check is not met (the driver differs from serving)"
        print(f"seed {seed} outcome: {verdict}")
        out[seed] = {"base_ok": ok, "D_base": [b["export"]["D"], b["lossless"]["D"]], "D_export": de, "D_lossless": dl, "outcome": verdict}
    print("JUDGE " + json.dumps(out))


if __name__ == "__main__":
    main()
