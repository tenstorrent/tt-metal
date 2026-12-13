# task #1775 (message 5339): table of card level 3 (task 1773's proof1773.py with the -18.0 run). Per fitting clip of job g (references limited to -6 dBFS peaks and
# reading -18.0 LUFS): loudness, sample peak, similarity, words, and pass or miss on the three lines of the rule block
# of tt-project/t1775/NOTES.md: (L) -19 <= LUFS <= -15, (P) peak <= -1.0 dBFS, (S) similarity >= 0.68,
# the woman's seed 44 >= 0.65. The verdict is over the 6 man and woman clips; the pier's rows stand beside.
# usage: proof1775.py <data dir> [<file for the first clip's line>]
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
for f in ("level-6fwd.out", "level-17.out", "level-18.out"):
    for r in rows(D / "level" / f):
        if "label" in r: lv[(r["label"], r["name"])] = r
def meas(lab): return {r["name"]: r for r in rows(D / "out" / lab / "measures.jsonl")}
def f2(v, fmt="%.2f"): return fmt % v if isinstance(v, (int, float)) else "-"
CASES = [("man", "va", "sA", True), ("woman", "vb", "sB", True), ("pier", "va", "sA", False)]
print("# Card level 3 (message 5339): references limited to -6 dBFS peaks and reading -18.0 LUFS, card file, 6 forwards, job g18\n")
print("In brackets: the clip before levelling, then at -17.2 LUFS with the same limit (task 1773).\n")
print("| case | seed | LUFS | peak dBFS | similarity | words | L -19..-15 | P <= -1 | S >= bar |")
print("|---|---|---|---|---|---|---|---|---|")
V = {}; first = None
for pic, arm, key, verdict in CASES:
    m, m0, m1 = meas(pic + "-card18"), meas(pic + "-card"), meas(pic + "-card17"); c = {"n": 0, "L": 0, "P": 0, "S": 0, "clips": [], "verdict": verdict}
    for s in (42, 43, 44):
        n = "%s-s%d" % (arm, s); q = m.get(n); l = lv.get((pic + "-card18", n))
        if not (q and l and isinstance(q.get(key), (int, float))):
            print("| %s | %d | no row | | | | - | - | - |" % (pic, s)); c["clips"].append({"seed": s, "row": False}); continue
        l0, l1 = lv.get((pic + "-card", n), {}), lv.get((pic + "-card17", n), {}); q0, q1 = m0.get(n, {}), m1.get(n, {})
        bar = 0.65 if (pic == "woman" and s == 44) else 0.68
        pL, pP, pS = -19.0 <= l["lufs"] <= -15.0, l["peak_db"] <= -1.0, q[key] >= bar
        c["n"] += 1; c["L"] += pL; c["P"] += pP; c["S"] += pS
        c["clips"].append({"seed": s, "row": True, "lufs": l["lufs"], "peak_db": l["peak_db"], "sim": round(q[key], 3), "bar": bar, "words": q.get("words"), "L": pL, "P": pP, "S": pS})
        print("| %s | %d | %.2f (%s; %s) | %.2f (%s; %s) | %.3f (%s; %s) | %s | %s | %s | %s |" % (pic, s, l["lufs"], f2(l0.get("lufs")), f2(l1.get("lufs")), l["peak_db"], f2(l0.get("peak_db")), f2(l1.get("peak_db")),
              q[key], f2(q0.get(key), "%.3f"), f2(q1.get(key), "%.3f"), q.get("words"), "pass" if pL else "miss", "pass" if pP else "miss", "pass" if pS else ("miss (bar %.2f)" % bar)))
        if first is None and verdict:
            first = "%s seed %d: %.2f LUFS (line -19 to -15: %s), peak %.2f dBFS (line -1.0 or under: %s), similarity %.3f (bar %.2f: %s)" % (pic, s, l["lufs"], "pass" if pL else "miss", l["peak_db"], "pass" if pP else "miss", q[key], bar, "pass" if pS else "miss")
    V[pic] = c
tot = {k: sum(c[k] for c in V.values() if c["verdict"]) for k in ("n", "L", "P", "S")}
miss = {k: ["%s seed %d" % (p, x["seed"]) for p, c in V.items() if c["verdict"] for x in c["clips"] if not x.get(k, False)] for k in ("L", "P", "S")}
holds = tot["n"] == 6 and tot["L"] == 6 and tot["P"] == 6 and tot["S"] == 6
print("\nVerdict over the 6 man and woman clips (%d read): loudness %d of 6, peak %d of 6, similarity %d of 6: %s." % (tot["n"], tot["L"], tot["P"], tot["S"], "holds" if holds else "does not hold"))
for k, name in (("L", "loudness"), ("P", "peak"), ("S", "similarity")):
    if miss[k]: print("- %s misses or has no row: %s" % (name, ", ".join(miss[k])))
p = V["pier"]
print("\nPier (rows beside, not in the verdict): %d read; loudness %d, peak %d, similarity %d inside the lines." % (p["n"], p["L"], p["P"], p["S"]))
print("\nPROOF18 " + json.dumps({"target": -18.0, "limit": -6.0, "holds": holds, "total": tot, "miss": miss, "cases": V}))
if len(sys.argv) > 2 and first: open(sys.argv[2], "w").write(first + "\n")
