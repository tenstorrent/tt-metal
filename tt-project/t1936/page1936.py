# Task 1936: index.html of the sheet /home/smarton/fasth3/private/t1936-erosmax-aliasing/ (page1927.py's form:
# per lane a stamp with render date, box and commit, the rows table, and the v/ and c/ files of sheet1936.sh).
# A lane = one box's folder of clips with its own base; an arm is compared only with the base of its lane.
#   page1936.py <page folder>
# Reads the lanes' table.txt (table1936.py), rows.jsonl and seconds.txt (parts1936.py); writes only index.html.
import datetime
import html
import json
import os
import sys

PAGE = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
D = "/home/smarton/fasth3/data/t1936"
SEEDS = ("42", "43", "44")
# (title, data folder, folder of the lane's v/ and c/ under the page, box and commit)
LANES = (
    ("blx04: full, refine3, samp-lcm, speed-off (all three parts at once), noise-held", f"{D}/clips", ".",
     "box blx04, tree c43101b15110, rendered 12-15 (broker jobs of the em4 README)"),
    ("om-f3-gbh02: samp-euler-lcm, samp-lcm-euler, noise-lo, noise-hi, upscale-plain", f"{D}/f302/out/t1936", "om-f3-gbh02",
     "box om-f3-gbh02, tree ba296b215de6 (build f1d42f712847)"),
    ("om-f3-gbh02: the three parts of speed-off, each alone", f"{D}/parts/t1936", "om-f3-gbh02-parts",
     "box om-f3-gbh02, tree ba296b215de6 (build f1d42f712847); each part is a job of its own beside the base of the lane above"),
    ("yyz2-c21u08: noise-lo, noise-hi, upscale-plain", f"{D}/f302/out/c21-c21a", "yyz2-c21u08",
     "box yyz2-c21u08, tree ba296b215de6 (build f1d42f712847)"),
    ("yyz2-c21u08: the three parts of speed-off, each alone", f"{D}/parts/c21-c21a", "yyz2-c21u08-parts",
     "box yyz2-c21u08, tree ba296b215de6 (build f1d42f712847); each part is a job of its own beside the base of the lane above"),
)
NOTES = {
    "noise-held": "DO NOT READ: the switch copies one frame's noise over all frames of the full-size pass and the frame fills with noise; the result of the switch's design, not a reading of an arm.",
}
e = html.escape


def pst(at):
    t = datetime.datetime.strptime(at, "%Y-%m-%dT%H:%M:%SZ") - datetime.timedelta(hours=8)
    return t.strftime("%m-%d %H:%M PST")


def stamp(d):
    """Render times and broker job tags of a lane, from its rows.jsonl (a parts view reads the folders it links)."""
    ds = {d}
    for b in os.listdir(d):
        p = os.path.join(d, b)
        if os.path.islink(p):
            ds.add(os.path.dirname(os.path.realpath(p)))
    out = []
    for x in sorted(ds):
        p = os.path.join(x, "rows.jsonl")
        if not os.path.exists(p):
            continue
        for l in open(p):
            r = json.loads(l)
            if r.get("kind") == "load" and "build" not in r.get("plan", []):
                out.append((r["at"], f"{pst(r['at'])} job {r['job']} ({', '.join(r['plan'])})"))
    return "; ".join(s for _, s in sorted(out))


def table(d):
    p = os.path.join(d, "table.txt")
    if not os.path.exists(p):
        return None
    for l in open(p):
        if l.startswith("T1936 TABLE "):
            return json.loads(l[12:])
    return None


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def media(rel, name, kind):
    p = os.path.join(PAGE, rel, name)
    if not os.path.exists(p):
        return ""
    src = e(os.path.normpath(os.path.join(rel, name)))
    if kind == "v":
        return f'<video controls preload="none" width="420" src="{src}"></video><br><a href="{src}">{e(name)}</a>'
    return f'<a href="{src}"><img loading="lazy" width="420" src="{src}"></a>'


out = ["""<!doctype html><meta charset="utf-8"><title>ErosMax fast aliasing arms (task 1936)</title>
<style>body{font:14px sans-serif;margin:16px}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #999;padding:3px 6px;vertical-align:top}
th{background:#eee}pre{background:#f4f4f4;padding:8px;white-space:pre-wrap}.no{color:#a00}.yes{color:#070}</style>
<h1>ErosMax fast: aliasing on teeth, lips and knit at low motion (FastH3 task 1936)</h1>"""]
out.append(f"<p>Page written {datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-8))).strftime('%Y-%m-%d %H:%M PST')}. "
           "Momo request, seeds 42-44, 10 s, 1344x768, 243 frames; the base is ErosMax fast as served (3 small + 1 full forwards, Euler, learned upscale). "
           "Every arm starts from its seed's own noise and is compared only with the base of its own box (lane). "
           "Figures are shim.py's at the end pose (frames 215-242) on the export as served today (hqdn3d, rounding 5x5 kernel at 0.25, x264 crf 17); lower = less aliasing. "
           "Videos: base left, arm right, under each its difference video (frame minus the frame before, times 8). Crops: 3x, nearest neighbour, base left, arm right. "
           "Luma lines are read on raw clips; the serving host corrects them for users.</p>")
out.append("<h2>The rule (written before any clip)</h2><pre>" + e(open(os.path.join(HERE, "RULE.txt")).read()) + "</pre>")
for title, d, rel, where in LANES:
    t = table(d) if os.path.isdir(d) else None
    if not t:
        continue
    out.append(f"<h2>{e(title)}</h2><p>{e(where)}. {e(stamp(d))}</p>")
    refs = t["refs"]
    lx = " / ".join(f3(refs.get(f"lx2v-srv-s{s}", {}).get("shim_end", {}).get("sweater")) for s in SEEDS)
    lm = " / ".join(f3(refs.get(f"lx2v-srv-s{s}", {}).get("shim_end", {}).get("mouth")) for s in SEEDS)
    out.append(f"<p>Our served LightX2V on the same scale, seeds 42 / 43 / 44: sweater {lx}, mouth {lm}.</p>")
    head = ("arm", "seed", "sweater arm / base (fall needed)", "mouth arm / base (fall needed)", "wall arm / base", "still-area flicker arm / base",
            "detail frames 0, 8, 24 arm / base", "teeth-pixel shimmer arm / base", "item 1 (fall)", "item 3 (wall, flicker)", "item 4 (frames 0-24)", "item 5 (background)")
    rows = []
    for arm, a in t["arms"].items():
        for s in SEEDS:
            v = a["seeds"].get(s)
            if not v:
                continue
            k = v["shim_k25_end"]
            ka, kb, need = k["arm"] or {}, k["base"] or {}, k["fall_needed"]
            it = v["items"]
            det = v.get("detail") or [None, None]
            cell = lambda x: '<span class="%s">%s</span>' % ("yes" if x else "no", "met" if x else ("not met" if x is not None else "no figure"))
            rows.append((e(arm), s, f"{f3(ka.get('sweater'))} / {f3(kb.get('sweater'))} ({f3(need['sweater'])})",
                         f"{f3(ka.get('mouth'))} / {f3(kb.get('mouth'))} ({f3(need['mouth'])})",
                         f"{f3(ka.get('wall'))} / {f3(kb.get('wall'))}", " / ".join(f"{x:.4f}" for x in v["F"]),
                         " / ".join(", ".join(f"{y:.3f}" for y in x) if x else "-" for x in det),
                         " / ".join(f"{x:.2f}" for x in v["teeth_px_shimmer"]), cell(it["1"]), cell(it["3"]), cell(it["4"]), cell(it["5"])))
        rows.append((e(arm), "seeds that meet it (of 3)", "", "", "", "", "", "") + tuple(str(a["items"].get(i)) for i in ("1", "3", "4", "5")))
    out.append("<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
    sp = os.path.join(d, "seconds.txt")
    if os.path.exists(sp):
        out.append("<p>Seconds per clip from the jobs' own lines (the first clip of a process is cold and not in the steady mean; base and each part are separate jobs on the same box; "
                   "load1 = the box's 1-minute load before the clip; not clean timing rows unless said):</p><pre>" + e(open(sp).read()) + "</pre>")
    for arm in list(t["arms"]) + (["full"] if rel == "." else []):  # full = the full recipe's clip, a reference of the blx04 lane
        note = f' <span class="no">{e(NOTES[arm])}</span>' if arm in NOTES else ""
        cells = {k: [] for k in ("v", "teeth", "knit", "still")}
        for s in SEEDS:
            cells["v"].append(media(rel, f"v/{arm}-s{s}.mp4", "v"))
            cells["teeth"].append(media(rel, f"c/{arm}-s{s}-teeth.mp4", "v"))
            cells["knit"].append(media(rel, f"c/{arm}-s{s}-knit.mp4", "v"))
            cells["still"].append("<br>".join(x for x in (media(rel, f"c/base-s{s}-teeth.png", "i"), media(rel, f"c/{arm}-s{s}-teeth.png", "i"),
                                                             media(rel, f"c/base-s{s}-knit.png", "i"), media(rel, f"c/{arm}-s{s}-knit.png", "i")) if x))
        if not any(any(c) for c in cells.values()):
            continue
        out.append(f"<h3>{e(arm)}{note}</h3><table><tr><th></th>" + "".join(f"<th>seed {s}</th>" for s in SEEDS) + "</tr>")
        for k, lab in (("v", "base | arm, differences under"), ("teeth", "teeth 3x, 49 frames around the teeth frame"), ("knit", "sweater 3x, frames 194-242"),
                       ("still", "stills 3x: teeth base, teeth arm, sweater base, sweater arm")):
            out.append(f"<tr><th>{e(lab)}</th>" + "".join(f"<td>{c}</td>" for c in cells[k]) + "</tr>")
        out.append("</table>")
tmp = os.path.join(PAGE, "index.html.tmp")
open(tmp, "w").write("\n".join(out) + "\n")
os.replace(tmp, os.path.join(PAGE, "index.html"))
print("T1936 PAGE", os.path.join(PAGE, "index.html"), "lanes", sum(1 for _, d, _, _ in LANES if os.path.isdir(d) and table(d)))
