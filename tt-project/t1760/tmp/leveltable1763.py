# task #1763 (message 5301): table of the loudness rows (lufs1763.py output files): the card file's label against the
# served file's (v1t), clip by clip (same picture, voice arm and seed). usage: leveltable1763.py <out.md> <rows file> ...
import sys, json, collections
rows = {}
for f in sys.argv[2:]:
    for ln in open(f):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if "label" in r and "lufs" in r:
            rows[(r["label"], r["name"])] = r
labels = sorted({k[0] for k in rows})
base = {l.split("-")[0]: l for l in labels if l.endswith("-v1t")}
out = []
P = out.append
P("| label | clip | LUFS | peak dBFS | RMS dBFS | v1t LUFS | gap LUFS | gap RMS | v1t peak |")
P("|---|---|---|---|---|---|---|---|---|")
gaps = collections.defaultdict(list)
for (lab, name), r in sorted(rows.items()):
    pic = lab.split("-")[0]
    if lab.endswith("-v1t") or name.startswith("wanc"):
        continue
    b = rows.get((base.get(pic, ""), name))
    if not b:
        P(f"| {lab} | {name} | {r['lufs']} | {r['peak_db']} | {r['rms_db']} | - | - | - | - |"); continue
    g = round(r["lufs"] - b["lufs"], 2); gr = round(r["rms_db"] - b["rms_db"], 2)
    arm = name.split("-")[0]
    gaps[(lab, arm)].append((g, gr, r, b))
    gaps[(lab, "all")].append((g, gr, r, b))
    P(f"| {lab} | {name} | {r['lufs']} | {r['peak_db']} | {r['rms_db']} | {b['lufs']} | {g:+.2f} | {gr:+.2f} | {b['peak_db']} |")
P("")
P("| label | arm | clips | card LUFS mean | v1t LUFS mean | gap LUFS mean (min..max) | gap RMS mean | card peak max dBFS | v1t peak max dBFS | peak after +gap gain |")
P("|---|---|---|---|---|---|---|---|---|---|")
m = lambda v: sum(v) / len(v)
for (lab, arm), v in sorted(gaps.items()):
    g = [x[0] for x in v]; gr = [x[1] for x in v]
    cl = m([x[2]["lufs"] for x in v]); bl = m([x[3]["lufs"] for x in v])
    cp = max(x[2]["peak_db"] for x in v); bp = max(x[3]["peak_db"] for x in v)
    P(f"| {lab} | {arm} | {len(v)} | {cl:.2f} | {bl:.2f} | {m(g):+.2f} ({min(g):+.2f}..{max(g):+.2f}) | {m(gr):+.2f} | {cp:.2f} | {bp:.2f} | {cp - m(g):+.2f} |")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print("\n".join(out[out.index("") + 1:]))
