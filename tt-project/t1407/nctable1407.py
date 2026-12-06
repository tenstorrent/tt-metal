"""Compact table of nearcopy1407.py rows: one line a clip, or --group for class means."""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
tag = sys.argv[2] if len(sys.argv) > 2 else "whole"
flt = sys.argv[3] if len(sys.argv) > 3 else ""
print(f"# measure={tag}  name | src | median d | near% (n) | near period m,r,conc | comb m=2..8 (min residue mean/median)")
for r in rows:
    if "error" in r:
        print(r["path"], "ERROR", r["error"]); continue
    nm = r.get("label") or r.get("name") or r["path"].split("/")[-1]
    if flt and flt not in nm and flt not in r["path"]:
        continue
    t = r[tag]
    comb = " ".join(f"{t['comb'][str(m)][0]:.2f}" if str(m) in t["comb"] else f"{t['comb'][m][0]:.2f}" for m in range(2, 9))
    print(f"{nm[:44]:44s} {r['src'][:8]} {t['median']:.3f} {100*t['near_share']:5.1f}% ({t['near_n']:3d}) {t['near_period']} | {comb}")
