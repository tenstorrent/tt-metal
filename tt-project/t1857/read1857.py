# t1857 reader: the per-clip table of a cell from the rows the box driver wrote (RULE-fl.txt, numeric lines only;
# the look lines are read apart). usage: python read1857.py <out root> <cell> [arms, default tw,s7]
import json, statistics as st, sys

root, cell = sys.argv[1], sys.argv[2]
arms = (sys.argv[3] if len(sys.argv) > 3 else "tw,s7").split(",")
FL = cell.endswith("-fl")
rows = {}
for a in arms:
    for l in open(f"{root}/{cell}/{a}/results.jsonl"):
        r = json.loads(l)
        if r["kind"] == "clip":
            rows[(a, r["seed"])] = r
out = []
print("luma lines are read on raw clips; the serving host corrects them for users")
for (a, s), r in sorted(rows.items(), key=lambda k: (k[0][1], arms.index(k[0][0]))):
    lv, d, P = r["level"], r["d"], r["picture_level"]
    M = sum(lv[60:181]) / 121
    o = {"cell": cell, "arm": a, "seed": s, "P": P, "f8": lv[8] - P, "f24": lv[24] - P, "f120": lv[120] - P,
         "mid": lv[121] - P, "M": M, "kept": abs(M - P) <= 20, "wall_s": r["wall_s"], "forwards": r["forwards"],
         "load1": r["load1"], "load1_end": r.get("load1_end"), "aiclk": r["aiclk"],
         "S24": r["sharp"]["24"]["S"], "S120": r["sharp"]["120"]["S"]}
    tw = rows.get(("tw", s))
    if tw is not None:
        o["sh24"] = o["S24"] / tw["sharp"]["24"]["S"]
        o["sh120"] = o["S120"] / tw["sharp"]["120"]["S"]
        o["soft"] = min(o["sh24"], o["sh120"]) < 0.80
        o["noise_eq"] = json.dumps(r["noise"], sort_keys=True) == json.dumps(tw["noise"], sort_keys=True)
    if FL:
        L = r["last_level"]
        m = st.median(d[60:219])
        steps = [abs(lv[n] - lv[n - 1]) for n in range(219, 243)]
        o.update(last=lv[242] - L, last_ok=abs(lv[242] - L) <= 10, m=m, flash=max(steps), flash_bad=max(steps) > 4.0,
                 jump=max(d[219:243]), jump_bad=any(x > 3 * m and x > 6.0 for x in d[219:243]),
                 fade=lv[242] - lv[218], fade_bad=abs(lv[242] - lv[218]) > 10)
    ev = r.get("ev") or []
    o["ev_n"] = len(ev)
    out.append(o)
    f = lambda x: f"{x:+.1f}"
    line = (f"{cell} {a} s{s}: f8 {f(o['f8'])} f24 {f(o['f24'])} f120 {f(o['f120'])} mid {f(o['mid'])} M-P {f(M - P)} "
            f"kept {o['kept']}")
    if "sh24" in o:
        line += f" | sharp/tw {o['sh24']:.2f} {o['sh120']:.2f} soft {o['soft']} noise_eq {o['noise_eq']}"
    if FL:
        line += (f" | last {f(o['last'])} ok {o['last_ok']} flash {o['flash']:.2f} jump {o['jump']:.2f} (m {m:.2f}) "
                 f"fade {f(o['fade'])} bad {o['flash_bad']}/{o['jump_bad']}/{o['fade_bad']}")
    line += f" | {o['wall_s']:.2f} s, {o['forwards']} fw, load {o['load1']:.0f}, aiclk {o['aiclk'][0]}-{o['aiclk'][1]}"
    print(line)
json.dump(out, open(f"{root}/{cell}/table.json", "w"), indent=1)
