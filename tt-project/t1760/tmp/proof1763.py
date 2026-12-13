# task #1763 (message 5314): table of the card level proof. Per fitting clip of job f: similarity, LUFS, sample peak,
# words, and pass or miss on the three lines of the rule block of 08:32 PST 12-13 (tt-project/t1760/NOTES.md).
# usage: proof1763.py <data dir>   (reads out/<label>/measures.jsonl, level/level-t.out, level/level-6fwd.out, level/level-p7.out)
import sys, json, pathlib
D = pathlib.Path(sys.argv[1])
def rows(f):
    out = []
    try:
        for ln in open(f):
            try: out.append(json.loads(ln))
            except ValueError: pass
    except OSError: pass
    return out
lv = {}
for f in ("level-6fwd.out", "level-p7.out", "level-t.out"):
    for r in rows(D / "level" / f):
        if "label" in r: lv[(r["label"], r["name"])] = r
def meas(lab): return {r["name"]: r for r in rows(D / "out" / lab / "measures.jsonl")}
CASES = [("man", "va", "sA", 0.794, 0.057), ("pier", "va", "sA", 0.819, 0.040), ("woman", "vb", "sB", 0.678, 0.044)]
TARGET = -21.5
print("# Card level proof (message 5314): references at %.1f LUFS, card file, 6 forwards, job f\n" % TARGET)
print("| case | seed | similarity (today) | LUFS (today; twin) | to twin LU | peak dBFS (today) | words | similarity | loudness | peak |")
print("|---|---|---|---|---|---|---|---|---|---|")
V = {}
for pic, arm, key, mean0, spread in CASES:
    m, m0 = meas(pic + "-cardt"), meas(pic + "-card"); sims = []; c = {"sim": 0, "loud": 0, "peak": 0, "n": 0, "clips": []}
    for s in (42, 43, 44):
        n = "%s-s%d" % (arm, s); q = m.get(n); l = lv.get((pic + "-cardt", n)); t = lv.get((pic + "-v1t", n)); l0 = lv.get((pic + "-card", n)); q0 = m0.get(n, {})
        if not (q and l and t):
            print("| %s | %d | no row | | | | | - | - | - |" % (pic, s)); continue
        d = l["lufs"] - t["lufs"]; ps, pl, pp = q[key] >= 0.68, abs(d) <= 1.5, l["peak_db"] <= -1.0
        sims.append(q[key]); c["n"] += 1; c["sim"] += ps; c["loud"] += pl; c["peak"] += pp
        c["clips"].append({"seed": s, "sim": round(q[key], 3), "lufs": l["lufs"], "twin": t["lufs"], "to_twin": round(d, 2), "peak_db": l["peak_db"], "words": q.get("words")})
        print("| %s | %d | %.3f (%s) | %.2f (%s; %.2f) | %+.2f | %.2f (%s) | %s | %s | %s | %s |" % (pic, s, q[key], q0.get(key, "-"), l["lufs"], l0["lufs"] if l0 else "-", t["lufs"], d,
              l["peak_db"], l0["peak_db"] if l0 else "-", q.get("words"), "pass" if ps else "miss", "pass" if pl else "miss", "pass" if pp else "miss"))
    if sims:
        c["mean"] = round(sum(sims) / len(sims), 3); c["mean_floor"] = round(mean0 - spread, 3); c["mean_ok"] = c["mean"] >= c["mean_floor"]
    V[pic] = c
print("\nCase means of the similarity against the floor (today's mean minus today's seed spread):")
for pic, c in V.items():
    if "mean" in c: print("- %s: mean %.3f, floor %.3f: %s" % (pic, c["mean"], c["mean_floor"], "pass" if c["mean_ok"] else "miss"))
tot = {k: sum(c[k] for c in V.values()) for k in ("sim", "loud", "peak", "n")}
print("\nLines over %d clips: similarity %d, loudness %d, peak %d at or inside the line; case means %s." % (tot["n"], tot["sim"], tot["loud"], tot["peak"], ", ".join("%s %s" % (p, "pass" if c.get("mean_ok") else "miss") for p, c in V.items())))
print("\n## Extra arm: pier + voice A at +7 dB with the reference's peaks limited to -6 dBFS (pier-cardlim) against pier-cardp7 (no limit)\n")
print("| seed | sA (no limit) | LUFS (no limit; twin) | to twin LU | peak dBFS (no limit) | crest dB (no limit) | words |")
print("|---|---|---|---|---|---|---|")
m, m0 = meas("pier-cardlim"), meas("pier-cardp7"); X = []
for s in (42, 43, 44):
    n = "va-s%d" % s; q = m.get(n); l = lv.get(("pier-cardlim", n)); l0 = lv.get(("pier-cardp7", n)); t = lv.get(("pier-v1t", n)); q0 = m0.get(n, {})
    if not (q and l and l0 and t):
        print("| %d | no row | | | | | |" % s); continue
    X.append({"seed": s, "sim": round(q["sA"], 3), "lufs": l["lufs"], "to_twin": round(l["lufs"] - t["lufs"], 2), "peak_db": l["peak_db"], "crest": round(l["peak_db"] - l["lufs"], 2), "crest_nolimit": round(l0["peak_db"] - l0["lufs"], 2), "words": q.get("words")})
    print("| %d | %.3f (%s) | %.2f (%.2f; %.2f) | %+.2f | %.2f (%.2f) | %.2f (%.2f) | %s |" % (s, q["sA"], q0.get("sA", "-"), l["lufs"], l0["lufs"], t["lufs"], l["lufs"] - t["lufs"], l["peak_db"], l0["peak_db"],
          l["peak_db"] - l["lufs"], l0["peak_db"] - l0["lufs"], q.get("words")))
print("\nPROOF " + json.dumps({"target": TARGET, "cases": V, "total": tot, "limit_arm": X}))
