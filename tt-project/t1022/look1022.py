"""t1022: the folder the user judges himself (chat message 1701, 14:29 PST 11-29): side-by-side mp4s (dense left, arm
right, same frames, labelled, 1288 px wide, h264 yuv420p, no audio) for eight seeds, a 2x face crop of seed 6, and a
one-page table per arm (T = low-res first 2, the default path of ltx-rt 4dd5215c522; sol/ = arm S, the same with Sol on
forward 4). CPU only; run the videos under harness/bin/fasth3-cpu.
  python3 -I look1022.py pick                  the eight seeds and how the two typical ones were picked
  python3 -I look1022.py videos <folder>       the mp4s (skips the ones already there)
  python3 -I look1022.py html <folder>         index.html and sol/index.html"""
import html, json, os, statistics, subprocess, sys

DENSE = "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s{}.mp4"
CLIPS = {"T": "/home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s{}.mp4",
         "S": "/home/smarton/fasth3/data/t1022/out/4dd5215c522c-first2/S_s{}.mp4"}
LABEL = {"T": "low-res first 2", "S": "low-res first 2 + Sol on forward 4"}
OLD = "/home/smarton/fasth3/private/lowres-v1t-10s-20seeds"
SHEET = "/home/smarton/fasth3/private/lowres-first2-v1t-10s"
NUMBERS = {"T": OLD + "/cause-T/numbers.json", "S": SHEET + "/sol/numbers.json"}
ARM_WORSE, DENSE_WORSE = [6, 9, 15, 18], [7, 12]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FACE = dict(seed=6, x=650, y=315, w=320, h=280, first=130, last=242)   # one crop box for both halves, source pixels


def rows(arm):
    """Per seed: imaging dense, arm; background dense, arm, ratio, counted; scene."""
    t = json.load(open(NUMBERS[arm]))["table"]
    out = {}
    for r in t[1:]:
        d = dict(zip(t[0], r))
        f = lambda k: float(d[k]) if d[k] else None
        out[int(d["seed"])] = dict(scene=d["move"], iq_d=f("imaging D"), iq_a=f("imaging S"), delta=f("delta"), bg_d=f("bg D px"),
                                   bg_a=f("bg S px"), ratio=f("ratio"), counted=d["counts"] == "yes",
                                   why=d["counts"][4:] if d["counts"] != "yes" else "")
    return out


def pick():
    """The two typical seeds: nearest the 20-seed medians of background ratio and imaging delta, each distance in
    units of that measure's interquartile range, among the seeds with a counted background row in neither list."""
    r = rows("T")
    ratio = {s: v["ratio"] for s, v in r.items() if v["counted"]}
    delta = {s: v["delta"] for s, v in r.items()}
    iqr = lambda x: (lambda q: q[2] - q[0])(statistics.quantiles(x, n=4))
    rule = json.load(open(NUMBERS["T"]))["rule"]
    mr, md = rule["bg_ratio_median"], rule["imaging_quality"]["median_delta"]
    ir, idl = iqr(list(ratio.values())), iqr(list(delta.values()))
    dist = {s: abs(ratio[s] - mr) / ir + abs(delta[s] - md) / idl for s in ratio if s not in ARM_WORSE + DENSE_WORSE}
    order = sorted(dist, key=dist.get)
    return dict(typical=order[:2], median_ratio=mr, median_delta=md, iqr_ratio=ir, iqr_delta=idl,
                dist={s: round(dist[s], 3) for s in order})


def seeds():
    return ARM_WORSE + DENSE_WORSE + pick()["typical"]


def half(i, label, chain=""):
    """One half: [chain,] scale to 644x368 unless the chain scaled it, a 28 px strip on top with the label."""
    esc = label.replace(":", "\\:").replace("'", "")
    return (f"[{i}:v]{chain or 'scale=644:368:flags=lanczos'},pad=iw:ih+28:0:28:black,"
            f"drawtext=fontfile={FONT}:text='{esc}':x=8:y=5:fontsize=18:fontcolor=white[h{i}]")


def encode(dense, arm, out, left, right, chain="", crf="23"):
    if os.path.exists(out):
        return
    fc = ";".join([half(0, left, chain), half(1, right, chain), "[h0][h1]hstack=inputs=2[v]"])
    tmp = out + ".part.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", dense, "-i", arm, "-filter_complex", fc, "-map", "[v]", "-an",
                    "-c:v", "libx264", "-preset", "slow", "-crf", crf, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-threads", "4", tmp], check=True)
    os.replace(tmp, out)
    print("wrote", out, os.path.getsize(out), flush=True)


def videos(folder):
    os.makedirs(folder + "/sol", exist_ok=True)
    f = FACE
    crop = (f"trim=start_frame={f['first']}:end_frame={f['last'] + 1},setpts=PTS-STARTPTS,"
            f"crop={f['w']}:{f['h']}:{f['x']}:{f['y']},scale=iw*2:ih*2:flags=bicubic,"
            f"drawtext=fontfile={FONT}:text='frame %{{eif\\:n+{f['first']}\\:d}}':x=8:y=h-26:fontsize=18:fontcolor=yellow")
    for arm, sub in (("T", ""), ("S", "sol/")):
        for s in seeds():
            encode(DENSE.format(s), CLIPS[arm].format(s), f"{folder}/{sub}s{s}.mp4", f"dense   seed {s}", f"{LABEL[arm]}   seed {s}")
        s = f["seed"]
        encode(DENSE.format(s), CLIPS[arm].format(s), f"{folder}/{sub}s{s}-face-2x.mp4", f"dense   seed {s}   2x crop",
               f"{LABEL[arm]}   seed {s}   2x crop", chain=crop, crf="18")


def old_pass1():
    """#1020's first blind pass of arm T (crops): per seed, who the rater called the worse picture."""
    key = json.load(open(OLD + "/blind/cause-T-key.json"))
    out = {}
    for line in open(OLD + "/blind/cause-T-ratings.txt"):
        p = [x.strip() for x in line.split("|")]
        if not p[0].startswith("pair"):
            continue
        k = key[str(int(p[0][4:]))]
        f = dict(x.split("=") for x in p[1:5])
        side = lambda v: "same" if v not in ("A", "B") else ("arm" if k[v] == "T" else "dense")
        out[k["seed"]] = dict(worse=side(f["overall"]), artifacts=side(f["artifacts"]))
    return out


def crop_pass(tally, name):
    d = json.load(open(f"{SHEET}/blind/{tally}"))["seeds"]
    arm = lambda v: {"T": "arm", "S": "arm"}.get(v, v)
    return {int(s): dict(worse=arm(v[name]["worse"]), artifacts=arm(v[name]["artifacts"])) for s, v in d.items()}


def frame_pass(tally, name):
    d = json.load(open(f"{SHEET}/blind/{tally}"))["seeds"]
    arm = lambda v: {"T": "arm", "S": "arm", "none": "same"}.get(v, v)
    return {int(s): dict(worse=arm(v[name]["overall"])) for s, v in d.items()}


def passes(arm):
    """(column title, per-seed votes, what the pass saw); 'arm' = the arm is the worse picture."""
    if arm == "T":
        return [("1", old_pass1(), "crops, #1020"), ("2", crop_pass("tally.json", "pass2"), "crops"),
                ("2m", crop_pass("tally.json", "pass2m"), "crops, sides mirrored"),
                ("3", frame_pass("tally3.json", "pass3"), "whole frames"),
                ("3m", frame_pass("tally3.json", "pass3m"), "whole frames, sides mirrored")]
    return [("S", crop_pass("tally-passS.json", "passS"), "crops"), ("Sm", crop_pass("tally-passS.json", "passSm"), "crops, sides mirrored"),
            ("Sf", frame_pass("tally-passSf.json", "passSf"), "whole frames"),
            ("Sfm", frame_pass("tally-passSf.json", "passSfm"), "whole frames, sides mirrored")]


VOTE = {"arm": ("arm worse", "#f4b6b6"), "dense": ("dense worse", "#b9e3b9"), "same": ("same", "")}


def cell(v, names=VOTE):
    t, c = names.get(v, (v, ""))
    return f'<td style="background:{c}">{t}</td>' if c else f"<td>{t}</td>"


def count(votes, names=("arm", "same", "dense")):
    return " / ".join(str(sum(v == n for v in votes)) for n in names)


CSS = """body{font-family:sans-serif;max-width:1340px;margin:1em auto;padding:0 .6em;color:#111}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #bbb;padding:3px 6px;text-align:right}
th{background:#eee}td.l,th.l{text-align:left}tr.pick td{font-weight:bold}tr.mean td{background:#f4f4f4;font-weight:bold}
video{width:100%;max-width:1288px;display:block;margin:.3em 0 1.2em}p.top{font-size:16px;margin:.35em 0}.g{color:#888}"""


def page(folder, arm):
    r, pk, ps = rows(arm), pick(), passes(arm)
    chosen = seeds()
    group = {**{s: "arm suspected worse" for s in ARM_WORSE}, **{s: "dense suspected worse" for s in DENSE_WORSE},
             **{s: "typical" for s in pk["typical"]}}
    crops = [p[1] for p in ps if "crops" in p[2] and "#1020" not in p[2]]
    st = None
    if arm == "S":
        st = [crop_pass("tally-passST.json", "passST"), crop_pass("tally-passST.json", "passSTm")]
    f = FACE
    top = {
        "T": ["<b>What this is.</b> 10Eros-Max v1.0 Turbo, 10 s text-to-video, 1344x768, 4 steps. Left: dense, all 4 forwards at "
              "full resolution (no low-res, no Sol; proved from the job log). Right: low-res first 2: forwards 1 and 2 at "
              "896x512, forwards 3 and 4 dense at full resolution (the default of ltx-rt 4dd5215c522). Same seeds, prompts and frames.",
              "<b>Speed.</b> 6.73 s a clip against 8.41 s before the commit (full resolution with Sol on the last forward); "
              "dense 8.91 s. Target 3.7 s.",
              "<b>Not done.</b> Every look so far was by AI on stills and crops: no playback, and no person has rated the clips. "
              "The votes below are AI votes."],
        "S": ["<b>What this is.</b> The same cell with Sol on top: forwards 1 and 2 at 896x512, forward 3 dense, forward 4 sparse "
              "(Sol-Attn). Left: dense, all 4 forwards at full resolution. Right: low-res first 2 + Sol on forward 4 "
              "(commit bd77b126e2a, not on ltx-rt). Same seeds, prompts and frames.",
              "<b>Speed.</b> 6.20 s a clip against 6.73 s for low-res first 2 alone and 8.41 s before; dense 8.91 s. Target 3.7 s.",
              "<b>Not done.</b> Every look so far was by AI on stills and crops: no playback, and no person has rated the clips. "
              "Not landed: it waits for this look."],
    }[arm]
    title = {"T": "Low-res first 2 forwards against dense: 10Eros-Max v1.0 Turbo, 10 s text, 4 steps",
             "S": "Low-res first 2 + Sol on forward 4 against dense: 10Eros-Max v1.0 Turbo, 10 s text, 4 steps"}[arm]
    h = [f"<!doctype html><meta charset=utf-8><title>{title}</title><style>{CSS}</style><h2>{title}</h2>"]
    h += [f'<p class=top>{t}</p>' for t in top]
    if arm == "T":
        h.append('<p>The same pairs with Sol on the last forward (not landed): <a href="sol/index.html">sol/</a></p>')
    else:
        h.append('<p>Back to low-res first 2 alone: <a href="../index.html">../</a></p>')
    h.append(f"<p>Clips: 8 seeds of the 20. Seeds {', '.join(map(str, ARM_WORSE))}: the arm is suspected worse. Seeds "
             f"{' and '.join(map(str, DENSE_WORSE))}: dense is suspected worse. Seeds {' and '.join(map(str, pk['typical']))}: typical, "
             f"picked as the two seeds nearest the 20-seed medians of background ratio ({pk['median_ratio']:.2f}) and imaging delta "
             f"({pk['median_delta']:+.4f}) of low-res first 2 against dense (distance to each median in units of that measure's "
             f"interquartile range, summed), among the seeds in neither list that have a counted background row. "
             f"Each mp4: 1288x396, h264, dense left, the arm right, same frames, <b>no audio</b> (the sound track is left out); made from the 1344x768 clips, "
             f"each half scaled to 644x368.</p>")
    h.append(f"<h3>Seed {f['seed']}: 2x face crop, frames {f['first']}-{f['last']} of 0-242</h3>"
             f"<p>The same crop box on both halves ({f['w']}x{f['h']} source pixels at x {f['x']}, y {f['y']}), enlarged 2x; the frame "
             f"number is in the picture. The seated woman's small face: in the arm it is blurred from about frame 145 and streaked "
             f"or garbled around frames 195 and 218 (seen by AI on stills).</p>"
             f'<video controls loop muted playsinline preload=metadata src="s{f["seed"]}-face-2x.mp4"></video>')
    h.append("<h3>Side by side</h3>")
    for s in chosen:
        h.append(f'<p id=s{s}><b>Seed {s}</b> ({group[s]}; {r[s]["scene"]}): <a href="s{s}.mp4">s{s}.mp4</a></p>'
                 f'<video controls loop muted playsinline preload=metadata src="s{s}.mp4"></video>')
    # the table
    h.append("<h3>All 20 seeds</h3><p>Imaging: VBench imaging quality (higher is better). Background: the background-stability "
             "measure, px a frame that the static background moves against the fitted camera (lower is steadier); ratio = arm / dense. "
             "Grey background rows are not counted in the means (reason in the last column). Blind passes: an AI rater saw both "
             "sides unlabelled and shuffled and named the worse picture; m = the same pairs with the sides mirrored. "
             "Bold rows: the eight seeds with clips.</p>")
    cols = ["seed", "clip", "shot", "imaging dense", "imaging arm", "delta", "bg dense px", "bg arm px", "ratio", "diff px"]
    cols += [f"pass {n}<br><small>{w}</small>" for n, _, w in ps]
    cols += [f"artifacts named<br><small>crop pass {n}</small>" for n, _, w in ps if "crops" in w and "#1020" not in w]
    if st:
        cols += ["S against T<br><small>crops</small>", "S against T<br><small>crops, mirrored</small>"]
    cols.append("note")
    h.append("<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr>")
    art = {"arm": ("in the arm", "#f4b6b6"), "dense": ("in dense", "#b9e3b9"), "same": ("neither or both", "")}
    stn = {"arm": ("S worse", "#f4b6b6"), "dense": ("T worse", "#b9e3b9"), "same": ("same", "")}
    for s in range(20):
        v = r[s]
        g = "" if v["counted"] else " class=g"
        bg = (f"<td{g}>{v['bg_d']:.3f}</td><td{g}>{v['bg_a']:.3f}</td><td{g}>{v['ratio']:.2f}</td><td{g}>{v['bg_a'] - v['bg_d']:+.3f}</td>"
              if v["bg_d"] is not None else "<td class=g>-</td>" * 4)
        link = f'<a href="s{s}.mp4">s{s}.mp4</a> {group[s]}' if s in chosen else ""
        row = (f"<td>{s}</td><td class=l>{link}</td><td class=l>{v['scene']}</td><td>{v['iq_d']:.4f}</td><td>{v['iq_a']:.4f}</td>"
               f"<td>{v['delta']:+.4f}</td>{bg}")
        row += "".join(cell(p[s]["worse"]) for _, p, _ in ps) + "".join(cell(p[s]["artifacts"], art) for p in crops)
        if st:
            row += "".join(cell(p[s]["worse"], stn) for p in st)
        note = ("not counted: " + v["why"]) if not v["counted"] else ""
        h.append(f"<tr{' class=pick' if s in chosen else ''}>{row}<td class=l>{html.escape(note)}</td></tr>")
    cnt = [s for s in range(20) if r[s]["counted"]]
    rule = json.load(open(NUMBERS[arm]))["rule"]
    iq = rule["imaging_quality"]
    row = (f"<td class=l colspan=3>mean (imaging: 20 seeds; background: {len(cnt)} counted)</td><td>{iq['mean_D']:.4f}</td>"
           f"<td>{iq['mean_S']:.4f}</td><td>{iq['mean_delta']:+.4f}</td><td>{rule['bg_mean_D']:.3f}</td>"
           f"<td>{rule['bg_mean_S']:.3f}</td><td>{rule['bg_ratio']:.2f}</td><td>{rule['bg_diff']:+.3f}</td>")
    row += "".join(f"<td>{count([p[s]['worse'] for s in range(20)])}</td>" for _, p, _ in ps)
    row += "".join(f"<td>{count([p[s]['artifacts'] for s in range(20)])}</td>" for p in crops)
    if st:
        row += "".join(f"<td>{count([p[s]['worse'] for s in range(20)])}</td>" for p in st)
    h.append(f"<tr class=mean>{row}<td class=l>votes: arm worse / same / dense worse</td></tr>")
    lower = sum(r[s]["delta"] < 0 for s in range(20))
    more = sum(r[s]["bg_a"] > r[s]["bg_d"] for s in cnt)
    row = (f"<td class=l colspan=3>median; seeds where the arm is worse</td><td></td><td></td>"
           f"<td>{iq['median_delta']:+.4f}; {lower} of 20</td><td></td><td></td>"
           f"<td>{rule['bg_ratio_median']:.2f}</td><td>{more} of {len(cnt)}</td>")
    h.append(f"<tr class=mean>{row}<td colspan={len(cols) - 10}></td></tr></table>")
    n2 = [n for n, _, w in ps if "crops" in w and "#1020" not in w]
    def who(p, side):
        ss = [str(s) for s in range(20) if p[s]["artifacts"] == side]
        return ("seeds " if len(ss) > 1 else "seed ") + ", ".join(ss) if ss else "no seed"
    h.append("<p>Artifacts named on the crop passes, by the raters' words alone: " + "; ".join(
        f"pass {n}: in the arm on {who(p, 'arm')}, in dense on {who(p, 'dense')}" for n, p in zip(n2, crops)) + "."
        + (" The independent reviewer (#1023) counted arm 5 seeds, dense 2 on these two passes: all the arm seeds come from the "
           "rater of pass 2m, whose votes lean to one side of the sheet; the reviewer's own look at the stills bore out seed 6 "
           "and perhaps 15 for the arm, and seeds 7 and 12 for dense. Seed 9 is slightly worse in the arm in both whole-frame "
           "passes." if arm == "T" else "") + "</p>")
    if arm == "T":
        h.append("<h3>The rule</h3><p><b>By rule (c) as first written, seed 6 is a miss.</b> Rule (c), fixed before the look: "
                 "the arm misses when a rater names warping, seams, bands or garbled detail in the arm only on a pair and a look at "
                 "that pair's clips confirms it. On seed 6 the rater of pass 2m named the woman's face smeared in the arm, and the "
                 "stills confirm it (the face crop above). <b>Rule (c2) was written after that result</b>: it counts both sides alike "
                 "on two further whole-frame passes (3 and 3m), because rule (c) turned round is met by dense on seeds 1, 4 and 7. "
                 "Under (c2) the count was: artifacts in the arm only on seeds 9 and 18, in dense only on 8 seeds "
                 "(4, 5, 6, 7, 11, 12, 13, 14). Whole frames do not resolve small faces. On enlarged face crops of seeds 6, 9, 15 "
                 "and 18 (AI, stills): seed 6 clear and seed 15 slight in the arm only, dense only none. "
                 "The commit landed on ltx-rt under (c2); serving keeps this cell's low-res off until this look.</p>")
    else:
        h.append("<h3>The rule</h3><p>Against dense this arm carries what low-res first 2 carries: <b>by rule (c) as first written "
                 "seed 6 is a miss here too</b> (the same face, alike in T and S), and rule (c2) was written after that result. "
                 "Against low-res first 2 alone (T), on the same scenes: S worse 1, same 18, T worse 1; mirrored 3 / 16 / 1; "
                 "enlarged face crops of seeds 6, 9, 15, 18 show no face defect in S that T lacks (AI, stills). "
                 "Background against dense +0.054 px a frame (limit 0.1). Not landed.</p>")
    sub = "" if arm == "T" else "sol/"
    open(f"{folder}/{sub}index.html", "w").write("\n".join(h) + "\n")
    print("wrote", f"{folder}/{sub}index.html")


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        print(json.dumps(pick()), seeds())
    elif sys.argv[1] == "videos":
        videos(sys.argv[2])
    else:
        page(sys.argv[2], "T"), page(sys.argv[2], "S")
