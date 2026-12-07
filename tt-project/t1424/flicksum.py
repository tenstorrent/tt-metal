"""task 1424: the table of flick-levers.sh's rows. usage: flicksum.py <flick-<set>.jsonl> ...
Per set (jsonl file), tag family, window and arm: each seed's numbers and the three-seed mean of
fl (whole window), fl_still (still pixels of that clip), fl_common and fl2_common (pixels still in every clip of
the call), with common_pct, and the arm's fl_common against arm S of the same call in percent."""
import collections
import json
import sys

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    per = collections.defaultdict(dict)  # (family, window, name) -> seed -> merged row
    for r in rows:
        fam = r["tag"].rsplit("-s", 1)[0]
        per[(fam, r["window"], r["name"])].setdefault(r["seed"], {}).update(r)
    print(f"# {path}")
    print(f"{'set':8} {'window':7} {'arm':6} {'seed':>5} {'n':>4} {'fl':>7} {'still%':>6} {'fl_still':>8} {'common%':>7} {'fl_common':>9} {'fl2_common':>10} {'vs S %':>7}")
    for (fam, win, name), seeds in per.items():
        base = per.get((fam, win, "S"), {})
        acc = collections.defaultdict(list)
        for s, r in seeds.items():
            b = base.get(s, {}).get("fl_common")
            rel = (r["fl_common"] / b - 1) * 100 if b and "fl_common" in r else float("nan")
            for k in ("fl", "still_pct", "fl_still", "common_pct", "fl_common", "fl2_common"):
                acc[k].append(r.get(k, float("nan")))
            acc["rel"].append(rel)
            print(f"{fam:8} {win:7} {name:6} {s:5d} {r.get('n', 0):4d} {r.get('fl', 0):7.3f} {r.get('still_pct', 0):6.1f} {r.get('fl_still', 0):8.4f} "
                  f"{r.get('common_pct', 0):7.1f} {r.get('fl_common', 0):9.4f} {r.get('fl2_common', 0):10.4f} {rel:+7.1f}")
        m = {k: sum(v) / len(v) for k, v in acc.items()}
        bm = [base[s]["fl_common"] for s in seeds if s in base and "fl_common" in base[s]]
        relm = (m["fl_common"] / (sum(bm) / len(bm)) - 1) * 100 if bm else float("nan")
        print(f"{fam:8} {win:7} {name:6} {'mean':>5} {len(seeds):4d} {m['fl']:7.3f} {m['still_pct']:6.1f} {m['fl_still']:8.4f} "
              f"{m['common_pct']:7.1f} {m['fl_common']:9.4f} {m['fl2_common']:10.4f} {relm:+7.1f}")
