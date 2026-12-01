#!/usr/bin/env python3
"""report1064.py: the tables and the page of task 1064 from the measured rows (CPU only, reads and prints).

  report1064.py emu     step 2: each arm beside the control and Chili, with its class by RULE.txt
  report1064.py pop     step 1 spread: Chili and our clips of the four slow-camera prompts (not one export)
  report1064.py page    writes index.html in the deliverable folder
  report1064.py chili   writes CHILI.txt there from parts/*.txt and the two tables
  report1064.py absent  one line per arm that is "absent" by RULE.txt (fin1064.sh notes each once)
"""
import html
import json
import os
import re
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])

D = "/home/smarton/fasth3/data/t1064/"
OUT = "/home/smarton/fasth3/private/fine-noise/chili-pipeline/"
LIMIT = {42: 2.13, 43: 2.00}     # Chili's fur F: at or under it the flicker is "absent" (RULE.txt)
ARMS = [("ctl", "control: our frames unchanged"),
        ("soft", "each frame blurred, Gaussian 0.58 px (fitted so our fur's detail amount A matches Chili's)"),
        ("zoom115", "our picture enlarged 1.15 times (Lanczos), as a closer framing draws the fur"),
        ("zoom130", "our picture enlarged 1.30 times (Lanczos)"),
        ("blend3", "each frame the mean of itself and its two neighbours"),
        ("rt-blend", "2:3 re-time by linear blend (our motion 1.5 times slower)"),
        ("rt-mi", "2:3 re-time by ffmpeg minterpolate (our motion 1.5 times slower)"),
        ("ctl-grain", "control + grain (ffmpeg noise c0s=4:c0f=t)"),
        ("soft-grain", "soft + grain"), ("blend3-grain", "blend3 + grain"),
        ("rt-blend-grain", "rt-blend + grain"), ("rt-mi-grain", "rt-mi + grain")]


def rows(*names):
    out = {}
    for n in names:
        p = n if n.startswith("/") else D + n
        if os.path.exists(p):
            for line in open(p):
                if line.strip():
                    r = json.loads(line)
                    out[r.get("tag") or r.get("label")] = r
    return out


def load():
    tools = rows("emu-tools.jsonl", "zoom-tools.jsonl")
    rh = rows("emu-rhythm.jsonl", "zoom-rhythm.jsonl")
    step1 = rows(OUT + "rhythm.jsonl")
    for s in (42, 43):
        rh["chili-s%d" % s] = step1["chili-hh-%d" % s]
    psnr = {}
    if os.path.exists(D + "emu-psnr.txt"):
        for m in re.finditer(r"PSNR (\S+)\.mp4: mean ([\d.]+) dB, lowest frame ([\d.]+)", open(D + "emu-psnr.txt").read()):
            psnr[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    bg = rows("bg-rows.jsonl")
    return tools, rh, psnr, bg


def klass(f, seed):
    return "absent" if f <= LIMIT[seed] else "weaker" if f < 2.875 else "same"


def reading(t, c):
    """How the arm's fur F moved against its detail amount A, both against the control of the same seed.
    "less detail": F fell in step with A (F/A within 15% of the control's)."""
    rf, ra = t["fur_b1"][0] / c["fur_b1"][0], t["fur_b1"][1] / c["fur_b1"][1]
    if rf >= 0.97:
        word = "no gain" if rf <= 1.03 else "worse"
    elif rf / ra > 1.15:
        word = "F falls less than A"
    elif rf / ra >= 0.85:
        word = "less detail"
    else:
        word = "F falls more than A"
    return "F x%.2f, A x%.2f: %s" % (rf, ra, word)


def absent():
    """One line per arm whose fur F is at or under Chili's on both seeds (RULE.txt: noted at once)."""
    tools = load()[0]
    for arm, what in ARMS:
        t = [tools.get("%s-s%d" % (arm, s)) for s in (42, 43)]
        c = [tools.get("ctl-s%d" % s) for s in (42, 43)]
        if all(t) and all(c) and t[0]["fur_b1"][0] <= LIMIT[42] and t[1]["fur_b1"][0] <= LIMIT[43]:
            print("%s|result: ABSENT %s (task 1064 step 2, CPU emulation on our lossless control, no render; %s). Fur F / A "
                  "%.2f / %.2f (seed 42) and %.2f / %.2f (seed 43), against Chili 2.13 / 3.27 and 2.00 / 3.03 and our control "
                  "3.29 / 5.82 and 2.99 / 5.25. Against the control: seed 42 %s; seed 43 %s. export: x264 qp 0, no sharpen; "
                  "all dense, exact math. The ghost check on the sheet and the full table follow in CHILI.txt." % (
                      arm, arm, what, *t[0]["fur_b1"], *t[1]["fur_b1"], reading(t[0], c[0]), reading(t[1], c[1])))


def armnotes():
    """One line per arm with both seeds scored that is not absent (those have their ABSENT note): arm|note text."""
    tools = load()[0]
    c = [tools.get("ctl-s%d" % s) for s in (42, 43)]
    for arm, what in ARMS[1:]:
        t = [tools.get("%s-s%d" % (arm, s)) for s in (42, 43)]
        if not (all(t) and all(c)):
            continue
        k = [klass(t[i]["fur_b1"][0], s) for i, s in enumerate((42, 43))]
        if k == ["absent", "absent"]:
            continue
        worse = max(k, key=["absent", "weaker", "same"].index) + ("" if k[0] == k[1] else ", seeds differ (%s, %s)" % tuple(k))
        print("%s|result: step 2 arm %s: %s (task 1064, CPU emulation on our lossless control, no render; %s). Fur F / A "
              "%.2f / %.2f (seed 42) and %.2f / %.2f (seed 43), against Chili 2.13 / 3.27 and 2.00 / 3.03 and our control "
              "3.29 / 5.82 and 2.99 / 5.25. Against the control: seed 42 %s; seed 43 %s. export: x264 qp 0, no sharpen; "
              "all dense, exact math." % (arm, arm, worse, what, *t[0]["fur_b1"], *t[1]["fur_b1"], reading(t[0], c[0]), reading(t[1], c[1])))


def cells(tag, tools, rh, psnr):
    t = tools[tag]
    w3 = "%.3f" % rh[tag]["whole"]["W3"] if tag in rh else "-"
    ps = "%.1f" % psnr[tag][0] if tag in psnr and psnr[tag][0] < 99 else "same" if tag in psnr else "-"
    if tag.startswith(("rt-", "zoom")):
        ps = "-"     # other moments of the clip (re-timed) or another framing (zoom) at each frame number: no pair
    return "%4.2f / %4.2f  %5.3f  %4.2f / %4.2f  %5.3f  %5s  %5.3f  %5s" % (
        t["fur_b1"][0], t["fur_b1"][1], t["fur_b1"][0] / t["fur_b1"][1], t["whole_b1"][0], t["whole_b1"][1],
        t["tex_ratio"], w3, t["shimmer_p90"], ps)


def emu():
    tools, rh, psnr, bg = load()
    print("export: every row of ours is x264 qp 0 (lossless), no sharpen, 1344x768, 243 frames at 24 frames a second; Chili's rows are Chili's own files (x264 crf 17).")
    print("attention: every row of ours is made from the control's frames (10Eros-Max Turbo, 8 forwards, all 8 dense, exact math, Euler); Chili's mode is not recorded.")
    print("columns: fur F / A and F/A (128x128 fur window, bandnoise.py 1-3 px band: F its frame-to-frame flicker, A its amount),")
    print("  whole-frame F / A, T (finenoise.py tex_ratio), W3 (weakest over strongest phase of the band's change by frame number mod 3,")
    print("  whole frame; 1 = no 3-frame rhythm), shimmer worst tenth (shimmer.py), PSNR to the control's same-numbered frame (luma, dB;")
    print("  none for the re-timed and the zoom arms: their frames show other moments or another framing).")
    print()
    head = "%-15s %-4s %-11s  %-5s  %-11s  %-5s  %-5s  %-5s  %-5s  %s" % ("arm", "seed", "fur F / A", "F/A", "whole F / A", "T", "W3", "shim", "PSNR", "against the control")
    print(head)
    for s in (42, 43):
        print("%-15s %-4d %s" % ("Chili", s, cells("chili-s%d" % s, tools, rh, psnr)))
    calls = []
    for arm, what in ARMS:
        have = [s for s in (42, 43) if "%s-s%d" % (arm, s) in tools]
        for s in have:
            tag = "%s-s%d" % (arm, s)
            print("%-15s %-4d %s  %s" % (arm, s, cells(tag, tools, rh, psnr), "" if arm == "ctl" else reading(tools[tag], tools["ctl-s%d" % s])))
        if len(have) == 2:
            k = [klass(tools["%s-s%d" % (arm, s)]["fur_b1"][0], s) for s in (42, 43)]
            worse = max(k, key=["absent", "weaker", "same"].index)
            calls.append("%-15s %s%s  (%s)" % (arm, worse, "" if k[0] == k[1] else ", seeds differ (%s, %s)" % tuple(k), what))
        elif have or arm in ("ctl", "soft", "blend3", "rt-blend", "rt-mi"):
            calls.append("%-15s not scored yet for both seeds" % arm)
    print()
    print("class by RULE.txt (fur F: absent = at or under Chili's 2.13 at seed 42 and 2.00 at seed 43; weaker = under 2.875; else same):")
    for c in calls:
        print("  " + c)
    if bg:
        print()
        print("background (t990/bgstab.py, the arm against the dense full-size control of the same seed; swim in px a frame, ratio 1 = the control's):")
        for label, r in bg.items():
            if r.get("valid"):
                print("  %-12s swim %.3f against the control's %.3f, ratio %.2f (own mask %.2f)" % (
                    label, r["arm"]["swim_mean"], r["dense"]["swim_mean"], r["arm"]["swim_mean"] / r["dense"]["swim_mean"], r.get("ratio_own", float("nan"))))
            else:
                print("  %-12s not valid: %s" % (label, r.get("why", "")))


def pop():
    rh, sp = rows("pop-rhythm.jsonl"), rows("pop-spectrum.jsonl")
    hi = lambda t: sum(sp[t]["whole"]["radial"][20:32]) / 12
    names = {"chili-slo": "Chili (own file, crf 17)", "turbo8e-slo": "our Turbo 8 forwards, Sol off (/v1 crf 20)",
             "mystic8e-slo": "our Mystic 8 forwards, Sol (/v1 crf 20)", "h3-slo": "our plain H3 (/v1 crf 20)"}
    print("export: NOT one export. Chili's rows are Chili's own files (x264 crf 17); ours are the chat agent's reference clips at the /v1 export (x264 ultrafast crf 20, no sharpen).")
    print("attention: our Turbo rows Sol off (dense); our Mystic rows Sol (sparse), not dense; plain H3 and Chili: not recorded.")
    print("columns: W3, P3 (the same for the plain frame difference), MV3 (for the encoder's motion vectors), mean motion px a frame,")
    print("  whole-frame F / A (rhythm1064.py's own band measure), power above 0.31 cycles per pixel, and Chili's power there over this clip's.")
    print("%-8s %-42s %5s %5s %5s %5s  %-11s %7s %s" % ("prompt", "clip", "W3", "P3", "MV3", "px", "F / A", "hi pow", "Chili / this"))
    for ex, what in ((1, "owl"), (2, "ex2"), (3, "ex3"), (4, "hedgehog")):
        for s in (42, 43):
            c = "chili-slo-ex%d-s%d" % (ex, s)
            for st in names:
                t = "%s-ex%d-s%d" % (st, ex, s)
                if t not in rh or t not in sp:
                    continue
                x, w = rh[t], rh[t]["whole"]
                print("%-8s %-42s %5.3f %5.3f %5.3f %5.2f  %4.2f / %4.2f %7.3g %.2f" % (
                    "%s s%d" % (what, s), names[st], w["W3"], w["P3"], x["MV3"], x["MV_mean_px"], w["F"], w["A"], hi(t), hi(c) / hi(t)))


def page():
    tools, rh, psnr, bg = load()
    e = html.escape
    p = ["<!doctype html><meta charset=utf-8><title>Chili's pipeline against ours (task 1064)</title><body style='font-family:sans-serif;max-width:1100px'>",
         "<h2>Chili's pipeline against ours: what is done between model and file</h2>",
         "<p>Each clip plays on its own. Our clips here are playable copies at the /v1 export (x264 ultrafast crf 20, no sharpen); "
         "the numbers under each are measured on the lossless export (x264 qp 0), never on these files. Chili's two clips are Chili's own files. "
         "Every clip of ours is made from the control's frames (10Eros-Max Turbo, 8 forwards, all dense, exact math): nothing was rendered for this page. "
         "The re-timed arms (rt-blend, rt-mi) play our motion 1.5 times slower. Looks named in CHILI.txt are by AI on stills; nobody has watched these clips play.</p>",
         "<p><a href=CHILI.txt>CHILI.txt</a> (the answer and tables) · <a href=RULE.txt>RULE.txt</a> (written before the measures)</p>"]
    def clip(title, tag, src):
        t = tools.get(tag)
        nums = "fur F / A %.2f / %.2f, whole frame %.2f / %.2f, T %.3f, shimmer worst tenth %.3f" % (
            t["fur_b1"][0], t["fur_b1"][1], t["whole_b1"][0], t["whole_b1"][1], t["tex_ratio"], t["shimmer_p90"]) if t else "not scored"
        if tag in rh:
            nums += ", W3 %.3f" % rh[tag]["whole"]["W3"]
        if os.path.exists(OUT + src):
            p.append("<h3>%s</h3><p>%s</p><video controls loop width=896 src='%s'></video>" % (e(title), e(nums), src))
    for s in (42, 43):
        clip("Chili, seed %d (Chili's own file)" % s, "chili-s%d" % s, "clips/chili-s%d.mp4" % s)
    for arm, what in ARMS:
        for s in (42, 43):
            clip("%s, seed %d: %s" % (arm, s, what), "%s-s%d" % (arm, s), "clips/%s-s%d.mp4" % (arm, s))
    for name, what in (("ghost-step1.png", "Step 1, a moving spine edge: Chili and our control, both seeds"),
                       ("fur-s42.png", "Fur window, seed 42: Chili, control and arms"), ("fur-s43.png", "Fur window, seed 43: Chili, control and arms"),
                       ("edge-s42.png", "A moving spine edge, seed 42: Chili, control and the blending arms"),
                       ("edge-s43.png", "A moving spine edge, seed 43: Chili, control and the blending arms")):
        if os.path.exists(OUT + "sheets/" + name):
            p.append("<h3>%s (look.py: 8 frames, their differences x6, an x-t strip)</h3><img src='sheets/%s' style='max-width:100%%'>" % (e(what), name))
    tmp = OUT + "index.html.tmp"
    open(tmp, "w").write("\n".join(p) + "\n")
    os.rename(tmp, OUT + "index.html")
    print("wrote", OUT + "index.html", "videos:", sum("<video" in x for x in p))


def chili():
    """CHILI.txt: the hand-written parts (parts/*.txt beside this script) around the two printed tables."""
    import contextlib
    import io
    here = os.path.dirname(os.path.abspath(__file__)) + "/parts/"
    part = lambda n: open(here + n).read().rstrip() + "\n"

    def printed(fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        return buf.getvalue()

    bar = "\n" + "=" * 100 + "\n"
    text = bar.join([
        part("answer.txt"),
        part("step1.txt"),
        "STEP 1, the spread: Chili's and our clips of the four slow-camera prompts, seeds 42 and 43.\n" + printed(pop) + part("pop.txt"),
        "STEP 2 (emulate). Post-steps applied on the CPU to our two control clips; nothing rendered.\n" + printed(emu) + "\n" + part("step2.txt"),
        part("step3.txt"),
        part("notrun.txt") + "\n" + part("next.txt"),
    ])
    tmp = OUT + "CHILI.txt.tmp"
    open(tmp, "w").write(text)
    os.rename(tmp, OUT + "CHILI.txt")
    print("wrote", OUT + "CHILI.txt", len(text.splitlines()), "lines")


if __name__ == "__main__":
    {"emu": emu, "pop": pop, "page": page, "absent": absent, "armnotes": armnotes, "chili": chili}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
