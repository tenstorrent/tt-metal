# Task 1927: its section of the page /home/smarton/fasth3/private/erosmax-fast-aliasing/ (task 1923's page).
# The section is put between two marker comments before the page's closing script (which pairs each colour video
# with the difference video under it); a rerun replaces it. Its files lie in <page>/t1927/ (clips and crops are
# hard links to the data folder, diff/ is written by diff1927.sh), so no name of task 1923 is touched.
# A rerun of task 1923's page1923.py rebuilds index.html whole: run this again after it.
#   page1927.py <data folder> <page folder>
import html
import json
import os
import sys

DATA, PAGE = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
STAMP = "rendered 12-14 18:52-18:55 PST, box yyz2-d30u08 (broker job 442), tree ltx-rt 03e000630779"
ENC = "libx264 veryfast crf 17"
B, E = "<!-- t1927 begin -->", "<!-- t1927 end -->"
SEEDS = (42, 43, 44)
ARMS = (("a", "a: 3 small + 1 full, Euler (fast as served)"), ("b", "b: 3 small + 1 full, LCM in both stages"))
VARS = (("u00", "none (hqdn3d only: the off state)"), ("u25", "unsharp 0.25 (as served)"), ("k25", "rounding kernel 0.25"), ("k15", "rounding kernel 0.15"), ("k10", "rounding kernel 0.10"))
MEAS = (("S", "S wall"), ("F", "F"), ("F23", "F23"), ("S_knit", "S knit"), ("S_mouth", "S mouth"), ("detail", "detail"))
LUMA = "luma lines are read on raw clips; the serving host corrects them for users"
srcs = []


def link(src, rel):
    dst = os.path.join(PAGE, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.link(src, dst)
    srcs.append(rel)
    return rel


def tab(head, rows):
    return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def seeds(x, fmt="{:.3f}"):
    return " / ".join(fmt.format(v) for v in x[:3]) + (" (" + fmt.format(x[3]) + ")" if len(x) > 3 else "")


t = json.load(open(os.path.join(DATA, "clips", "table.json")))
picks = json.load(open(os.path.join(DATA, "crops", "picks.json")))
teeth = [json.loads(line) for line in open(os.path.join(DATA, "crops", "teeth.jsonl"))]
o = [B, "<h2>12-14 evening: the rounding kernel on first-generation frames, and the teeth of Euler against LCM (task 1927)</h2>"]
ans = os.path.join(HERE, "answer1927.html")
if os.path.exists(ans):
    o.append(open(ans).read())
o.append(
    "<p>One new raw render (broker job 442 on yyz2-d30u08, arms a and b, seeds 42 to 44, the same start noise as job 410: the six frame hashes "
    "are equal). Each export below is made from those raw frames in one step (first generation): hqdn3d, then the filter named, then "
    f"{ENC} with serving's x264-params; F23 is read on a crf 23 copy. The card's recipe is 8 small + 3 full with its refine sampler and no export "
    "sharpen; arm a differs in steps (3 + 1) and, with unsharp, in the export filter; arm b differs in steps and sampler (LCM in both stages). "
    "Per seed 42 / 43 / 44 (mean).</p>"
)
for arm, what in ARMS:
    o.append(f"<h3>Arm {html.escape(what)}</h3>")
    o.append(tab(["export filter after hqdn3d"] + [n for _, n in MEAS], [[name] + [seeds(t["table"][arm][v][k]) for k, _ in MEAS] for v, name in VARS]))
o.append("<h3>The rule on these rows</h3><pre>" + html.escape("\n".join(x for x in t["text"] if x.startswith(("rule,", "control,")))) + "</pre>")
if t.get("kcheck"):
    k = t["kcheck"]
    o.append(f"<h3>The kernels against unsharp's own blur weights (frame {k['frame']} of {html.escape(k['clip'])}, after hqdn3d, interior pixels)</h3>")
    o.append(
        "<p>Kernel of strength num/den: unsharp's blur is B/256 with B = (1 4 6 4 1) x (1 4 6 4 1); off-centre weights -num x B, centre "
        "256 (den + num) - 36 num, rdiv 1 / (256 den). ffmpeg's convolution rounds to nearest; unsharp floors. strength fit: the least-squares "
        "factor of (pixel - blur) in the filter's change.</p>"
    )
    o.append(tab(["variant", "filter", "the rest of the check"], [[v, "<code>" + html.escape(r["filter"]) + "</code>", html.escape(json.dumps({a: b for a, b in r.items() if a not in ("weights", "filter")}))] for v, r in k["rows"].items()]))
o.append("<h3>Task 1923's second-generation rows beside (arm a, seeds 42 / 44)</h3>")
o.append(tab(["filter", "S wall", "F", "S knit", "detail"], [[n] + [seeds(x) for x in r] for n, r in t["g2_task1923"].items()]))
o.append("<h3>The rule, written before the job</h3><pre>" + html.escape(open(os.path.join(HERE, "RULE.txt")).read()) + "</pre>")

o.append("<h3>Teeth: arm a (Euler) over arm b (LCM), none export, 3x nearest-neighbour crops of the mouth box</h3>")
o.append(f"<p>Frames: {html.escape(picks['rule'])}; picked before any crop was made. A reading of the teeth is by look.</p>")
for s in SEEDS:
    o.append(f"<div class='cap'>seed {s}, frames {picks['picks'][str(s)]['frames']}. {STAMP}.</div><img src='{link(os.path.join(DATA, 'crops', f'sheet-teeth-s{s}.png'), f't1927/crops/sheet-teeth-s{s}.png')}'>")
o.append(tab(["arm", "seed", "S mouth (frames 215-242)", "mouth box shimmer, frames 24-238", "teeth pixels alone", "teeth pixels at the six frames"], [[r["arm"], r["seed"], f"{t['table'][r['arm']]['u00']['S_mouth'][SEEDS.index(r['seed'])]:.3f}", r["mouth_shimmer_24_238"], r["teeth_shimmer_24_238"], r["teeth_px_at_picks"]] for r in teeth]))
o.append(f"<h3>Head shift and brightness of frames 0 to 8 against the start picture</h3><p>{LUMA}. Shift: the head window of the start picture found in frame t (whole pixels, dy &gt; 0 is down); D: the largest down-shift over frames 1 to 8. Brightness: mean grey of frame t minus the start picture's, in grey levels.</p>")
o.append(tab(["arm", "seed", "dy, frames 0-8", "dx, frames 0-8", "D", "brightness, whole frame, frames 0-8", "brightness, head window, frames 0-8"], [[r["arm"], r["seed"], r["shift_dy"], r["shift_dx"], r["D_1_8"], r["bright_frame"], r["bright_head"]] for r in teeth]))

o.append("<h3>Clips: colour over difference</h3><p>Difference video: frame minus the frame before, absolute per colour channel, times 8. Play the colour video; the difference video under it follows.</p>")
for s in SEEDS:
    for arm, what in ARMS:
        o.append(f"<h4>seed {s}, arm {html.escape(what)}</h4><div class='g'>")
        for v, name in VARS:
            c = f"{arm}-s{s}-{v}"
            x = t["table"][arm][v]
            i = SEEDS.index(s)
            col = link(os.path.join(DATA, "clips", c + ".mp4"), f"t1927/clips/{c}.mp4")
            dif = f"t1927/diff/{c}-diff.mp4"
            srcs.append(dif)
            o.append(
                f"<div class='c'><div class='cap'><b>arm {arm}, {name}</b>, seed {s}. S {x['S'][i]:.3f}, F {x['F'][i]:.3f}, F23 {x['F23'][i]:.3f}, detail {x['detail'][i]:.3f}. "
                f"{STAMP}; {ENC}.</div><video class='col' src='{col}' controls loop muted preload='none'></video><video class='dif' src='{dif}' loop muted preload='none'></video></div>"
            )
        o.append("</div>")
o.append(E)
missing = [r for r in srcs if not os.path.exists(os.path.join(PAGE, r))]
if missing:
    sys.exit(f"page1927: {len(missing)} sources missing, e.g. {missing[:3]}")
frag = "\n".join(o)
index = os.path.join(PAGE, "index.html")
page = open(index).read()
if B in page:
    page = page[: page.index(B)] + frag + page[page.index(E) + len(E) :]
else:
    at = page.rindex("<script>")
    page = page[:at] + frag + "\n" + page[at:]
with open(index + ".tmp", "w") as f:
    f.write(page)
os.replace(index + ".tmp", index)
print(f"page1927: section written, {len(srcs)} sources, {len(frag)} bytes")
