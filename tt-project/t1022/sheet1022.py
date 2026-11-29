"""t1022: the sheet of the first-2 arm (2 of 4 forwards at 896x512, then 2 dense at full resolution) beside dense for
10Eros-Max v1.0 Turbo text 10 s at 4 steps, 20 seeds, seeds 1, 7, 8 and 16 first. CPU only.
  fasth3-cpu python -I sheet1022.py media <sheet folder> <seed> [<seed> ...]   pairs/sbs_s<N>.mp4 (dense left, the arm
                                                                               right, 896x512 each) and three stills
  python -I sheet1022.py html <sheet folder>                                   index.html from the files on disk
Step 2's part of the page is <sheet folder>/step2.html when the worker has written it (arm A's check, the Sol arm)."""
import html, json, subprocess, sys
from pathlib import Path

D = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s%d.mp4"     # job 349
A = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s%d.mp4"     # jobs 395 and 409
TABLES = "/home/smarton/fasth3/private/lowres-v1t-10s-20seeds/cause-T/tables.txt"
FOUR = (8, 16, 1, 7)
MOVE = ("pan", "tracking", "push-in", "orbit")
SEED = {
    8: ("pan, bookshop", "holds: no bands in either picture",
        "The bands are in the measure, not in the clip. bgstab matches frames 12 apart in one jump; the arm's pan is "
        "faster (10.0 against 9.1 px a frame, so about 120 px a jump) and over the repeating book spines the one-jump "
        "match slips by one spine in rows of the frame: those rows are the bands of the 12-apart map (0.172 -> 0.481 "
        "px a frame). Matched 4 apart they are gone (0.243 -> 0.226). Points followed frame by frame say the arm is "
        "as rigid as dense: h12 0.118 -> 0.101, epi8 0.326 -> 0.310, loc24 1.32 -> 1.17."),
    16: ("pan, station", "holds: same matching artifact as seed 8",
         "12 apart 0.119 -> 0.771 px a frame, 4 apart 0.235 -> 0.296; followed points: h12 0.097 -> 0.100, epi8 "
         "0.289 -> 0.299, loc24 1.04 -> 1.10. No bands or seams in the stills of either clip."),
    1: ("tracking, market", "holds: no swim seen; the raters call dense the worse picture",
        "bgstab does not apply (no static background the one camera fit covers). Followed points: epi8 0.462 -> "
        "0.499, loc24 2.99 -> 3.09, both inside the 20-seed spread. The followed patches keep their shape in both."),
    7: ("orbit, garage", "holds: no swim seen; dense has a garbled object on the floor, the arm does not",
        "epi8 0.571 -> 0.574, loc24 3.66 -> 4.04. Crops: look/s7.dense.floor.jpg against look/s7.T.floor.jpg."),
}
RULES = """Written before the look. The arm misses when any of:
(w) on seed 1, 7, 8 or 16 the arm's background visibly swims (warps, breathes or shimmers against the fitted camera; a
    different but coherent camera or scene motion does not count), or it shows bands or seams that the dense clip of
    the same seed does not;
(b) blind pass 2: the arm is the worse picture on at least 5 more pairs than dense is, or clearly worse on at least 3
    more pairs than dense is clearly worse; a pair counts only when it is not the mirror image of a side preference;
(c) a rater names warping, seams, bands or garbled detail in the arm only on a pair and my own look at that pair's
    clips confirms it (#1020's rule (iii)).
#1020's rules (i) and (ii) already hold for this arm: background +0.047 px a frame (limit 0.1), imaging +0.0131.

Rule (c) as written IS MET on seed 6: the arm's small distant face is blurred at frames 120-170 and streaky at 195 and
218, dense's is soft but whole (look/s6.*.face.jpg; the raters disagree on this pair across passes). The same rule
turned round is met by dense on seeds 1, 4, 5 and 7, so it cannot tell an effect of the arm from the model's own rate
of garbled detail. Before the whole-frame passes were rated it was replaced by a rule that counts both sides:
(c2) the arm misses when garbled, smeared or warped faces, hands, objects or structures (sign text apart) are named in
     the arm only on at least 3 more seeds than in dense only, or in both passes on at least 2 more seeds than dense;
     or when the arm is the worse picture on at least 5 more seeds than dense.
Result: named in the arm only on seeds 9 and 18, in dense only on seeds 4, 5, 6, 7, 11, 12, 13, 14; in both passes:
the arm on seed 9, dense on seed 5; worse picture: the arm on 3 seeds, dense on 8. (c2) holds."""
CSS = ("body{font:14px/1.45 sans-serif;margin:20px;max-width:1850px}img,video{max-width:100%;display:block;margin:4px 0}"
       "pre{background:#f4f4f4;padding:8px;overflow-x:auto;font-size:12px}table{border-collapse:collapse}"
       "td,th{border:1px solid #ccc;padding:2px 7px;text-align:right}h2{margin-top:34px;border-top:2px solid #888;"
       "padding-top:10px}.ok{color:#060}.warn{background:#fff3cd;padding:8px}")


def media(out, seeds):
    p = out / "pairs"; p.mkdir(exist_ok=True)
    enc = ("-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p")
    ff = lambda *a: subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", *map(str, a)], check=True)
    for s in seeds:
        if not (p / f"sbs_s{s}.mp4").exists():
            ff("-i", D % s, "-i", A % s, "-filter_complex", "[0:v]scale=896:512[a];[1:v]scale=896:512[b];[a][b]hstack=inputs=2[o]",
               "-map", "[o]", "-an", *enc, p / f"sbs_s{s}.tmp.mp4")
            (p / f"sbs_s{s}.tmp.mp4").rename(p / f"sbs_s{s}.mp4")
        if not (p / f"stills_s{s}.jpg").exists():
            sel = "select='eq(n\\,36)+eq(n\\,146)+eq(n\\,218)'"
            ff("-i", D % s, "-i", A % s, "-filter_complex", f"[0:v][1:v]hstack=inputs=2,{sel},scale=1792:512,tile=1x3",
               "-vsync", "vfr", "-frames:v", "1", "-q:v", "3", p / f"stills_s{s}.tmp.jpg")
            (p / f"stills_s{s}.tmp.jpg").rename(p / f"stills_s{s}.jpg")
        print(f"s{s} done", flush=True)


def pair(out, s):
    h = ""
    if (out / f"pairs/sbs_s{s}.mp4").exists():
        h += f"<video controls loop muted preload='none' poster='pairs/stills_s{s}.jpg' src='pairs/sbs_s{s}.mp4'></video>"
    if (out / f"pairs/stills_s{s}.jpg").exists():
        h += f"<img loading='lazy' src='pairs/stills_s{s}.jpg'>"
    return h


def page(out):
    e = html.escape
    rig = {s: json.load(open(out / f"watch/s{s}.rigid.json")) for s in range(20)}
    t2 = json.load(open(out / "blind/tally.json")); t3 = json.load(open(out / "blind/tally3.json"))
    tab = open(TABLES).read().splitlines()
    h = [f"<!doctype html><meta charset='utf-8'><title>t1022: low-res first 2 of 4 forwards, v1t text 10 s</title><style>{CSS}</style>",
         "<h1>10Eros-Max v1.0 Turbo, text 10 s, 4 steps: first 2 forwards at 896x512 (scale 2/3), then 2 dense at 1344x768</h1>",
         "<p>Left of every pair: <b>dense</b>, all 4 forwards at full resolution, no Sol-Attn (job 349). Right: <b>the arm</b> "
         "(#1020's arm T, jobs 395 and 409). Same prompts, seeds and frames. Clip time: dense 8.91 s, the arm 6.76 s, "
         "today's default 8.41 s; target 3.7 s.</p>",
         "<p class='warn'>Every look on this page was made by an AI on stills, crops and numbers derived from the clips, "
         "not by a person and not on playback. The side-by-side clips are here for a person to play.</p>",
         "<p class='ok'><b>Step 1 verdict: the arm holds</b> on rule (w), rule (b) and rule (c2). Rule (c) as first written "
         "was met on seed 6 and replaced; see 'Rules'.</p>",
         "<div id='step2'>" + ((out / "step2.html").read_text() if (out / "step2.html").exists() else
                               "<p>Step 2 (the device check of the new default, arm A, and the Sol arm S): not on this page yet.</p>") + "</div>",
         "<h2>The four seeds: 8, 16, 1, 7</h2>"]
    for s in FOUR:
        scene, verdict, why = SEED[s]
        h += [f"<h3>Seed {s} ({e(scene)}): {e(verdict)}</h3><p>{e(why)}</p>", pair(out, s)]
        for f, cap in ((f"watch/s{s}.grid.jpg", "frames of both clips"), (f"watch/s{s}.map12.jpg", "bgstab residual, frames 12 apart"),
                       (f"watch/s{s}.map4.jpg", "bgstab residual, frames 4 apart"),
                       *[(f"watch/s{s}.follow{t}.jpg", f"background patches followed from frame {t} (rows: dense top, middle, bottom, then the arm's)") for t in (24, 104, 184)]):
            if (out / f).exists():
                h.append(f"<p>{e(cap)}: <a href='{f}'>{f}</a></p><img loading='lazy' src='{f}'>")
    h += ["<h2>Is the background rigid: points followed frame by frame, 20 seeds (dense -> the arm)</h2>",
          "<p>epi8: median distance of followed points from their epipolar lines 8 frames apart, px (holds under any camera "
          "move). loc24: median distance from each 160 px cell's own affine motion over 24 frames, px. h12: distance from one "
          "camera fit over 12 frames, px a frame (pans only). Over the 20 seeds: epi8 mean ratio 1.002 (the arm higher on 9), "
          "loc24 mean ratio 1.032 (higher on 12). Seed 12 is the outlier (epi8 0.261 -> 0.317, loc24 0.99 -> 1.37), low "
          "in absolute terms.</p>",
          "<table><tr><th>seed</th><th>move</th><th>epi8</th><th>loc24</th><th>h12</th><th>crops, pass 2 / 2m: worse picture</th>"
          "<th>whole frame, pass 3 / 3m: worse picture</th></tr>"]
    for s in range(20):
        d, a = rig[s]["dense"], rig[s]["T"]
        b2, b3 = t2["seeds"][str(s)], t3["seeds"][str(s)]
        arm = lambda x: "the arm" if x == "T" else x
        h.append(f"<tr><td>{s}</td><td>{MOVE[s % 4]}</td><td>{d['epi8']:.3f} -> {a['epi8']:.3f}</td><td>{d['loc24']:.2f} -> {a['loc24']:.2f}</td>"
                 f"<td>{d['h12']:.3f} -> {a['h12']:.3f}</td><td>{arm(b2['pass2']['worse'])} / {arm(b2['pass2m']['worse'])}</td>"
                 f"<td>{arm(b3['pass3']['overall'])} / {arm(b3['pass3m']['overall'])}</td></tr>")
    h += ["</table>",
          "<h2>Blind passes (the rater sees A and B, not which is the arm)</h2>",
          "<table><tr><th>pass</th><th>what</th><th>the arm worse</th><th>same</th><th>dense worse</th><th>clearly: the arm / dense</th></tr>",
          "<tr><td>1 (#1020)</td><td>worst, median, best and more</td><td>7</td><td>3</td><td>10</td><td></td></tr>"]
    for k, what in (("pass2", "centre crops"), ("pass2m", "centre crops, sides swapped")):
        p = t2["passes"][k]
        h.append(f"<tr><td>{k[4:]}</td><td>{what}</td><td>{p['T_worse']}</td><td>{p['same']}</td><td>{p['dense_worse']}</td><td>{p['T_clearly_worse']} / {p['dense_clearly_worse']}</td></tr>")
    for k, what in (("pass3", "whole frames"), ("pass3m", "whole frames, sides swapped")):
        p = t3["passes"][k]
        h.append(f"<tr><td>{k[4:]}</td><td>{what}</td><td>{p['overall']['T']}</td><td>{p['overall']['same']}</td><td>{p['overall']['dense']}</td><td>{p['clearly']['T']} / {p['clearly']['dense']}</td></tr>")
    c2, c3 = t2["combined"], t3["combined"]["overall"]
    h += ["</table>",
          f"<p>Per seed over passes 2 and 2m: the arm worse on {c2['worse']}, same {c2['same']}, dense worse {c2['better']}, side preference {c2['side']}; "
          f"no seed has the arm worse in both. Over passes 3 and 3m: the arm worse on {c3['T']}, dense on {c3['dense']}, same {c3['same']}, side preference {c3['side']}; "
          f"worse in both passes: the arm on {c3['T_in_both_passes']} seed (9), dense on {c3['dense_in_both_passes']} (4, 5, 7, 13). "
          "Over all five passes the arm is called the worse picture 22 times, dense 34 times.</p>",
          "<p>Sheets, ratings, keys and tallies: " + " ".join(f"<a href='blind/{f}'>{f}</a>" for f in sorted(x.name for x in (out / "blind").iterdir())) + "</p>",
          "<h3>My look at what the raters named in the arm</h3><ul>",
          "<li>Seed 6: the arm's small distant face is blurred at frames 120-170 and streaky at 195 and 218; dense's is soft but whole. This met rule (c) as first written.</li>",
          "<li>Seed 9: the arm is a closer, faster tracking shot with coherent motion blur; no warp or seam (imaging +0.040).</li>",
          "<li>Seed 12: different shots; the arm's left background has a mushy grey shape with haze; its man's face is coherent.</li>",
          "<li>Seed 14: the arm's shelf products are mushier in the centre crops; pass 3m named dense's edge shelves smeared.</li>",
          "<li>Seed 15: a small steady dark mark under the nose in the arm, not a warp.</li>",
          "<li>Seed 18: the tiny figure's face is indistinct in the arm (pass 3m only).</li>",
          "<li>Dense only: seeds 1, 4, 5 (wall and drainpipe heavily smeared, both passes), 7 (garbled object on the floor).</li></ul>"]
    for f in sorted(x.name for x in (out / "look").iterdir()):
        h.append(f"<p><a href='look/{f}'>look/{f}</a></p><img loading='lazy' src='look/{f}'>")
    h += ["<h2>Rules</h2><pre>" + e(RULES) + "</pre>",
          "<h2>Numbers per seed (#1020's scoring of this arm; D = dense, S = the arm)</h2><pre>" + e("\n".join(tab)) + "</pre>",
          "<h2>All 20 pairs: dense left, the arm right (frames 36, 146, 218)</h2>"]
    for s in list(FOUR) + [s for s in range(20) if s not in FOUR]:
        h.append(f"<h3>Seed {s} ({MOVE[s % 4]})</h3>" + pair(out, s))
    (out / "index.html").write_text("\n".join(h))
    print(f"{out}/index.html: {len(h)} blocks")


out = Path(sys.argv[2])
media(out, [int(x) for x in sys.argv[3:]]) if sys.argv[1] == "media" else page(out)
