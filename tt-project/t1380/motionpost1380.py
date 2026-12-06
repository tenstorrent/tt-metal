#!/usr/bin/env python3
"""The motion row of a further shape of task #1380 (st31, st4, ero4), one shape at a time.

  motionpost1380.py <shape>            print the two notes (nothing is sent)
  motionpost1380.py <shape> --post     send them: the reply to sulphur first, then ROWS motion <shape> and
                                       ROWS sulphur-note <shape>; each step leaves a marker and is not sent twice
  motionpost1380.py --all [--post]     every shape that has its 6 dynamic_degree scores and is not posted yet

Exit 0 when every shape asked for is posted (or printed), 3 when a shape still lacks a score, 5 when a shape's
motion line misses (not sent by --post: a model run words that note), 6 when a note is too long, 4 when ttp fails.
Figures come from the shape's TABLE.txt (refreshed here by shape1380.py) and the VBench logs; the look lines are
the summary of the shape's LOOK.txt (an AI's look, stills only).
"""
import datetime
import os
import re
import subprocess
import sys
import zoneinfo

ROOT = "/home/smarton/fasth3/tt-metal"
BT = "/home/smarton/fasth3/private/blur-textonly"
D = f"{ROOT}/tt-project/t1380"
REPLY = "225e7f3275c94fe1"
KEY = "MINIMAX_H3_PROMPT_KEYFRAMES=0"
KEYURL = "https://github.com/tenstorrent/tt-metal/commit/3170ed33b257"
EXPORT = "x264 veryfast crf 17 mbtree=0 export from lossless frames (*-raw.mp4)"
SEEDS = (42, 43, 44)
TWO = "MINIMAX_H3_LOWRES_STEPS={s}, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned, MINIMAX_H3_REFINE_STEPS={r}"
SHAPES = {
    "st31": dict(
        pre="ero-ex4fl-10-f3r1e", stream=True, short="first+last stream, 3 small + 1 full Euler",
        mode="first+last frame (stream clip)", recipe="two passes, 3 small + 1 full Euler forwards",
        req="num_inference_steps=4 (3 small forwards), MINIMAX_H3_SAMPLER=euler, " + TWO.format(s=3, r=1),
        earlier="65cfedb9488dd979",
        action="the prompted action (hedgehog gestures and speaks, rabbit leans in and raises a paw) shows in both arms on 3 of 3 seeds, "
               "the tree-request hedgehog a little more active on seeds 42 and 44; camera steady",
        bglook="KEPT in both arms on 3 of 3 seeds; frame 242 reaches the end picture"),
    "st4": dict(
        pre="ero-ex4fl-10-f4e", stream=True, short="first+last stream as served, one pass 4 Euler",
        mode="first+last frame (stream clip, as served)", recipe="one pass, 4 Euler forwards",
        req="num_inference_steps=5 (4 forwards), MINIMAX_H3_SAMPLER=euler, no two-pass keys",
        earlier="d54bfdd0f21216f7",
        action="the prompted action shows in both arms on seeds 42 and 44; on seed 43 the hedgehog's gesture and the rabbit's lean and paw show "
               "in both arms and the rabbit's open mouth in neither (counts against neither arm); the arms differ by a shift of a few frames only",
        bglook="KEPT in both arms on 3 of 3 seeds"),
    "ero4": dict(
        pre="ero-ex4s-10-f4r3l", stream=False, short="start picture, 4 small + 3 full LCM",
        mode="start picture", recipe="two passes, 4 small + 3 full LCM forwards",
        req="num_inference_steps=5 (4 small forwards), MINIMAX_H3_SAMPLER=lcm, " + TWO.format(s=4, r=3),
        earlier="eb19295978b4c5cf",
        action="the prompted action (hedgehog gestures and speaks, rabbit leans in and raises a paw) shows in both arms on 3 of 3 seeds",
        bglook="tree request REPAINTED on 3 of 3 seeds (seed 44 in part; on seed 43 the view moves closer), text-only KEPT on 3 of 3"),
}


def pst():
    return datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %m-%d")


def scores(shape):
    """{arm: [score or None per seed]} from the VBench logs."""
    fake = os.environ.get("MOTIONPOST_FAKE")  # a wording check of the print mode only, e.g. 0,0,0,0,0,0
    if fake and "--post" not in sys.argv:
        v = [float(x) for x in fake.split(",")]
        return {"tree": v[:3], "text": v[3:]}
    out = {}
    for arm in ("tree", "text"):
        out[arm] = []
        for s in SEEDS:
            p = f"{BT}/{shape}/vb/{SHAPES[shape]['pre']}-{arm}-s{s}.dd.log"
            m = re.search(r'"dynamic_degree":\s*([\d.]+)', open(p).read()) if os.path.exists(p) else None
            out[arm].append(float(m.group(1)) if m else None)
    return out


def refresh(shape):
    tmp = f"{BT}/{shape}/TABLE.txt.tmp"
    with open(tmp, "w") as f:
        subprocess.run([f"{ROOT}/python_env/bin/python", "-I", f"{D}/shape1380.py", shape], stdout=f, check=True)
    os.replace(tmp, f"{BT}/{shape}/TABLE.txt")
    return open(f"{BT}/{shape}/TABLE.txt").read()


def row(table, name, arm):
    m = re.search(rf"^\s+{re.escape(name)}\s+{arm}\s+(\S+)\s+(\S+)\s+(\S+)\s+mean\s+(\S+)", table, re.M)
    if not m:
        raise SystemExit(f"row not found: {name} {arm}")
    return m.groups()


def line(table, start):
    m = re.search(rf"^\s+{re.escape(start)}\s*(.*)$", table, re.M)
    if not m:
        raise SystemExit(f"line not found: {start}")
    return m.group(1).strip()


def fmt(v):
    return "/".join(f"{x:g}" for x in v)


def compose(shape):
    S = SHAPES[shape]
    sc = scores(shape)
    if any(x is None for arm in sc.values() for x in arm):
        return None
    t = refresh(shape)
    mt, mx = sum(sc["tree"]) / 3, sum(sc["text"]) / 3
    dif = mx - mt
    holds = dif >= -0.10 - 1e-9
    six = sc["tree"] + sc["text"]
    floor = ("The score is 0 or 1 a clip and sits at its floor (0) in both arms on every seed, so it does not tell the arms apart here; "
             "the look carries the motion reading." if max(six) == 0 else
             "The score is 0 or 1 a clip and sits at its top (1) in both arms on every seed, so it does not tell the arms apart here."
             if min(six) == 1 else
             "The score is 0 or 1 a clip, so one clip moves the three-seed mean by 0.33; it is not at its floor in both arms.")
    dd = (f"VBench dynamic_degree seeds 42/43/44: tree {fmt(sc['tree'])} mean {mt:.2f}, text-only {fmt(sc['text'])} mean {mx:.2f}; "
          f"text-only less tree {dif:+.2f} -> the -0.10 line {'HOLDS' if holds else 'MISSES'}.")
    h = {a: [row(t, f"head detail f{f}", a)[3] for f in (8, 24, 120)] for a in ("tree", "text", "console")}
    head = (f"BOX=100,330,320,240 MARGIN=16, frames 8/24/120: text-only {'/'.join(h['text'])}, tree {'/'.join(h['tree'])}, "
            f"TT Console (its start-picture row) {'/'.join(h['console'])}")
    drop = {a: row(t, "head drop D px (export)", a) for a in ("tree", "text", "console")}
    ducks = {a: sum(int(x) for x in row(t, "ducks (D >= 3 px)", a)[:3]) for a in ("tree", "text")}
    secs = line(t, "seconds per clip, timed clips only").split("):")[-1].strip()
    lines = {k: line(t, k) for k in ("flicker:", "background:", "frame 0:", "fur (head window, frames 8/24/120):")}
    if S["stream"]:
        lines["last"] = line(t, "last frame (stream):")
    m3 = "HOLDS" if "text-only HOLDS" in line(t, f"M3 for {shape}:") else "MISSES"
    title = f"ErosMax v1t, {S['short']}, 10 s 1344x768, text-only ({KEY}) against the tree request, same noise"
    fl1 = ("At its floor (0) in both arms on every seed: it does not tell the arms apart." if max(six) == 0 else
           "At its top (1) in both arms on every seed: it does not tell the arms apart." if min(six) == 1 else
           "Not at its floor in both arms; one clip moves the mean by 0.33.")
    n1 = (f"ROWS motion {shape} ({title}): {dd} {fl1} Look (an AI's, stills only): {S['action']}. "
          f"Head fur {head}. Other rows: ROWS {shape}; M3 lines {m3}.")
    if S["stream"]:
        rec = ("The key is recommended for first+last-frame requests at every length and size, and no spot pair is needed for this mode. "
               "Only 10 s 1344x768 is measured; other lengths and sizes are not measured.")
    else:
        rec = ("The key is recommended for start-picture requests of this recipe at 10 s 1344x768; the 5 s and portrait spot pairs follow "
               "in a second note from the default-commit task (task #1385).")
    if not holds or m3 != "HOLDS":
        rec = "No recommendation yet for this shape: a rule line misses as written (see Rule below)."
    n2 = "\n".join(x for x in [
        f"ErosMax v1t, {S['mode']}, {S['recipe']}: with the dynamic_degree row in, the text-only prompt ({KEY}) holds every rule line "
        f"against the tree request. {rec} This is the row promised in {S['earlier']}; the full rows follow.",
        f"Request: model ErosMax v1t (the 10Eros-Max low-step file), mode {S['mode']}, 10 s (243 frames) 1344x768, hedgehog ex4, seeds 42/43/44, "
        f"same noise in both arms (blx04 job 158). {S['req']}. The text-only arm adds {KEY} to the request (key landed in {KEYURL}, "
        f"task #1385); the tree request is the default (the picture also goes into the prompt).",
        f"Rows, three-seed means, text-only against the tree request, both arms on the same export ({EXPORT}):",
        f"- motion: {dd} {floor}",
        f"- action look (an AI's look, stills only: frames 0/60/121/182/242 and strips): {S['action']}.",
        f"- background kept: {lines['background:']} Look: {S['bglook']}.",
        f"- flicker (first.py on the x264 crf 17 export, both arms): {lines['flicker:']}",
        f"- head fur {head}. Line: {lines['fur (head window, frames 8/24/120):']}",
        f"- frame 0: {lines['frame 0:']}",
        f"- head drop D px, seeds 42/43/44: tree {'/'.join(drop['tree'][:3])}, text-only {'/'.join(drop['text'][:3])}, TT Console "
        f"{'/'.join(drop['console'][:3])}; clips that duck (D >= 3 px): tree {ducks['tree']} of 3, text-only {ducks['text']} of 3.",
        f"- last frame against the last picture: {lines['last']}" if S["stream"] else "",
        f"- seconds a clip (device, timed seeds 43 and 44): {secs}.",
        f"Rule: flicker, background, frame 0, fur{', last frame' if S['stream'] else ''}: each HOLDS; motion (-0.10 line and the look): "
        f"{'HOLDS' if holds else 'MISSES'}." if m3 == "HOLDS" else f"Rule: M3 {m3} on the measured lines (see the lines above); motion: "
        f"{'HOLDS' if holds else 'MISSES'}.",
        f"Pairs (tree request left, text-only right): {BT}/t10/pairs/{shape}/tree-vs-text-s42.mp4, -s43.mp4, -s44.mp4. "
        f"Table: {BT}/{shape}/TABLE.txt; look: {BT}/{shape}/LOOK.txt.",
        "[Authored by AI]"] if x)
    return dict(n1=n1, n2=n2, holds=holds and m3 == "HOLDS")


def ttp(*args):
    r = subprocess.run(["ttp", *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)


def post(shape, c):
    M = f"{BT}/{shape}"
    if not os.path.exists(f"{M}/sulphur-note.posted"):
        rc, out = ttp("note", "--reply", REPLY, c["n2"])
        open(f"{M}/sulphur-note.out", "w").write(out)
        if rc:
            print(f"{shape}: the sulphur reply failed rc={rc}: {out[-300:]}")
            return 4
        ids = [x for x in re.findall(r"\b[0-9a-f]{16}\b", out) if x != REPLY]
        open(f"{M}/sulphur-note.posted", "w").write(f"{ids[0] if ids else 'id-not-printed'} {pst()}\n")
    sid = open(f"{M}/sulphur-note.posted").read().split()[0]
    if not os.path.exists(f"{M}/motion-note.posted"):
        rc, out = ttp("note", c["n1"])
        if rc:
            print(f"{shape}: ROWS motion failed rc={rc}: {out[-300:]}")
            return 4
        open(f"{M}/motion-note.posted", "w").write(pst() + "\n")
    if not os.path.exists(f"{M}/sulphur-note-row.posted"):
        rc, out = ttp("note", f"ROWS sulphur-note {shape}: {sid} (reply to {REPLY}, sent {open(f'{M}/sulphur-note.posted').read().split(None, 1)[1].strip()}): "
                      f"the {shape} motion row with its full rows, request keys, rule lines and pair files; the earlier rows note was {SHAPES[shape]['earlier']}.")
        if rc:
            print(f"{shape}: ROWS sulphur-note failed rc={rc}: {out[-300:]}")
            return 4
        open(f"{M}/sulphur-note-row.posted", "w").write(pst() + "\n")
    print(f"{shape}: posted, sulphur note {sid}")
    return 0


def main():
    a = sys.argv[1:]
    do_post = "--post" in a
    shapes = list(SHAPES) if "--all" in a else [x for x in a if x in SHAPES]
    worst = 0
    for shape in shapes:
        if "--all" in a and os.path.exists(f"{BT}/{shape}/sulphur-note-row.posted"):
            continue
        c = compose(shape)
        if c is None:
            sc = scores(shape)
            print(f"{shape}: {sum(x is not None for v in sc.values() for x in v)} of 6 scores")
            worst = max(worst, 3)
            continue
        if len(c["n1"]) > 900 or len(c["n2"]) > 4000:
            print(f"{shape}: too long: ROWS {len(c['n1'])} of 900, sulphur {len(c['n2'])} of 4000")
            worst = max(worst, 6)
            continue
        if not do_post:
            print(f"--- {shape} ROWS ({len(c['n1'])} chars)\n{c['n1']}\n--- {shape} sulphur ({len(c['n2'])} chars)\n{c['n2']}")
        elif not c["holds"]:
            print(f"{shape}: a rule line misses; not sent by --post")
            worst = max(worst, 5)
        else:
            worst = max(worst, post(shape, c))
    return worst


if __name__ == "__main__":
    sys.exit(main())
