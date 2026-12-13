"""table1739.py: the rows of task 1739 as text, per seed, from the measure files (no mean is formed here).
Line C pairs: task 1712's bg-{hft,flt,lxt}.jsonl (seeds 42-44) and this task's bg-{flt,lxt}.jsonl (45-47).
Own still area: this task's bg-one-<m>-t-s<seed>.jsonl. Line A: lx.lines.txt and lx.lines-t1712.txt.
Seconds: results.jsonl of outB/<m> (call_s), tree head and host load where the row has them."""
import glob, json, os
D = "/home/smarton/fasth3/data/t1739"; D12 = "/home/smarton/fasth3/data/t1712"; M = D + "/measures"

def rows(p):
    out = []
    try:
        for l in open(p):
            try:
                out.append(json.loads(l))
            except ValueError:
                pass
    except OSError:
        pass
    return out

def side(d):
    d = d or {}
    return "cam %s px, static_frac %s, swim %s" % (d.get("cam_px"), d.get("static_frac"), d.get("swim_mean"))

print("== line C, pairs (ratio_own | reference | arm)")
for f in [D12 + "/measures/bg-hft.jsonl", D12 + "/measures/bg-flt.jsonl", D12 + "/measures/bg-lxt.jsonl", M + "/bg-flt.jsonl", M + "/bg-lxt.jsonl"]:
    for r in rows(f):
        print("  %-8s ratio_own %s valid %s | %s | %s   [%s]" % (r.get("label"), r.get("ratio_own"), r.get("valid"), side(r.get("dense")), side(r.get("arm")), os.path.basename(os.path.dirname(os.path.dirname(f)))))
print("== line C, the clip's own still area (bgstab --one)")
for f in sorted(glob.glob(M + "/bg-one-*-t-s4*.jsonl")):
    for r in rows(f):
        print("  %-14s valid %s swim_mean %s swim_p95 %s cam %s px mask_frac %s scored_frac %s" % (os.path.basename(f)[7:-6], r.get("valid"), r.get("swim_mean"), r.get("swim_p95"), r.get("cam_px"), r.get("mask_frac"), r.get("scored_frac")))
print("== line A, LightX2V first+last")
for f in [M + "/lx.lines-t1712.txt", M + "/lx.lines.txt"]:
    try:
        keep = False
        for l in open(f):
            if l.startswith("=="):
                keep = "-e" in l.split()[-1][-3:] or l.rstrip().endswith("-e")
                if keep:
                    print("  " + l.rstrip())
            elif keep:
                print("  " + l.rstrip()[:110])
    except OSError:
        print("  (no %s)" % f)
print("== seconds per clip (call_s), as rendered")
for m in ("hf", "fl", "lx"):
    for r in rows(D + "/outB/%s/results.jsonl" % m):
        if r.get("clip") and not r.get("warm_up_clip") and r.get("call_s") is not None:
            print("  %-44s %s s  load %s  latent %s" % (r["clip"], r.get("call_s"), r.get("served_load"), r.get("latent_sha256")))
