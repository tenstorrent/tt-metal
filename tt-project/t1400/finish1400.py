#!/usr/bin/env python3
"""finish1400.py compose <result folder> <out folder>   (task 1400)

Words the ending of the task once scene 2's six VBench dynamic_degree scores are in, from the files of the result
folder only (table-s1.json, table-s2.json, signflick-s2.json, ROWS-s1.txt, ROWS-s2.txt, vb/). It writes, into the
out folder: vbench-s2.txt (the note `ROWS motion2-vbench s2`), sulphur.txt (the one reply to sulphur),
sulphur-rows.txt (the note `ROWS sulphur-note motion2`), receipt.txt (evidence for obligation o497) and result.json
(the done hand-off with the chat message).

Exit 0: line (a) holds on both scenes and every other line reads as it did when these texts were written (scene 1
holds all, scene 2 misses line (e) only): the texts are written.
Exit 3: line (a) misses on a scene: nothing is written; the scores, the seeds that differ and their pair paths are
printed, and a run words the rows with its look (no note to sulphur; the coordinator decides).
Exit 4: anything else (a score lacking, another line changed, a row not found, the reply too long).
"""
import glob
import json
import os
import re
import sys

SEEDS = (42, 43, 44)
CASE = {"s1": "ex6", "s2": "ex5w"}
RDEF = "/home/smarton/fasth3/private/blur-textonly/motion2"
COMMIT = "https://github.com/tenstorrent/tt-metal/commit/4357e651603e"
CARD = "https://huggingface.co/TenStrip/10Eros-Max"


def die(code, why):
    print("finish1400: " + why)
    sys.exit(code)


def rows_after(lines, head):
    """The tree and text rows that follow the first line starting with `head`: per-seed values and the mean."""
    for i, l in enumerate(lines):
        if l.startswith(head):
            out = {}
            for l2 in lines[i + 1:i + 4]:
                arm = "tree" if l2.strip().startswith("tree request") else "text" if l2.strip().startswith("text-only") else None
                if arm is None:
                    continue
                v = [re.search(r"s%d\s+([\d.]+)" % s, l2) for s in SEEDS]
                m = re.search(r"mean\s+([\d.]+)", l2)
                if not all(v) or not m:
                    die(4, "row not read after '%s': %s" % (head, l2.strip()[:120]))
                out[arm] = ([float(x.group(1)) for x in v], float(m.group(1)))
            if set(out) != {"tree", "text"}:
                die(4, "rows not found after '%s'" % head)
            return out
    die(4, "no line starts with '%s'" % head)


def first_pass(lines):
    for l in lines:
        if l.startswith("First pass"):
            got = re.findall(r"s(\d\d) PSNR ([\d.]+) dB PCC ([\d.]+)", l)
            if [int(g[0]) for g in got] != list(SEEDS):
                die(4, "first-pass line not read")
            return [float(g[1]) for g in got], [float(g[2]) for g in got]
    die(4, "no first-pass line")


def reconcile(lines):
    out = {}
    for i, l in enumerate(lines):
        m = re.match(r"\s+reconcile (tree request|text-only): (.*)", l)
        if m:
            t = m.group(2).strip() + " " + lines[i + 1].strip()
            t = re.sub(r"\((?:one small forward|one full forward)[^)]*\) ", "", t)
            if "against" not in t or "residue" not in t:
                die(4, "reconcile line not read: " + t[:120])
            out["tree" if m.group(1) == "tree request" else "text"] = t
    if set(out) != {"tree", "text"}:
        die(4, "reconcile lines not found")
    return out


def vb_scores(R, scene):
    """The scores straight from the per-clip logs, and where each clip was scored."""
    sc, where, jobs = {}, {}, set()
    for arm in ("tree", "text"):
        sc[arm] = []
        for s in SEEDS:
            tag = "%s-%s-10-%s-s%d" % (scene, CASE[scene], arm, s)
            v = None
            try:
                for l in open(os.path.join(R, "vb", tag + ".log"), errors="replace"):
                    if l.startswith("VB "):
                        v = json.loads(l[3:]).get("dynamic_degree")
            except OSError:
                pass
            sc[arm].append(v)
        # the arm's list log, and before it the logs of extra list calls for single clips of the arm
        # (score-<scene>-<arm>-*.log, e.g. scene 2's tree request s44, sent to exabox in run 5071)
        for p in sorted(glob.glob(os.path.join(R, "vb", "score-%s-%s*.log" % (scene, arm)))):
            try:
                for l in open(p, errors="replace"):
                    m = re.match(r"fasth3-score: (\S+) done in (\d+) s(?: \((.*)\))?", l)
                    if m:
                        w = m.group(3) or ""
                        where[m.group(1)] = "exabox" if w.startswith("exabox job") else "blx04"
                        jobs.update(re.findall(r"exabox job (\d+)", w))
            except OSError:
                pass
    return sc, where, jobs


def f0(v):
    return "%d" % round(v)


def trio(v, fmt="%s"):
    return ", ".join(fmt % x for x in v)


def main():
    if len(sys.argv) != 4 or sys.argv[1] != "compose":
        die(4, "usage: finish1400.py compose <result folder> <out folder>")
    R, OUT = sys.argv[2], sys.argv[3]
    try:
        t1 = json.load(open(os.path.join(R, "table-s1.json")))
        t2 = json.load(open(os.path.join(R, "table-s2.json")))
        sf = json.load(open(os.path.join(R, "signflick-s2.json")))
        r1 = open(os.path.join(R, "ROWS-s1.txt")).read().split("\n")
        r2 = open(os.path.join(R, "ROWS-s2.txt")).read().split("\n")
    except (OSError, ValueError) as e:
        die(4, "input not read: %s" % e)

    # the scores, from the logs and from the tables
    vb, where, jobs = {}, {}, set()
    for sc, t in (("s1", t1), ("s2", t2)):
        vb[sc], w, j = vb_scores(R, sc)
        where.update(w)
        jobs |= j
        for arm in ("tree", "text"):
            if any(v is None for v in vb[sc][arm]):
                die(4, "scene %s arm %s lacks a score: %s" % (sc, arm, vb[sc][arm]))
            if [float(v) for v in vb[sc][arm]] != [None if v is None else float(v) for v in t["M1"][arm]]:
                die(4, "table-%s.json M1 %s %s differs from the logs %s: rebuild the table" % (sc, arm, t["M1"][arm], vb[sc][arm]))
        if not all(t["equal_noise"].values()):
            die(4, "scene %s: the start noise is not equal in both arms" % sc)
    mean = {sc: {a: sum(vb[sc][a]) / 3.0 for a in ("tree", "text")} for sc in vb}
    a_ok = {sc: mean[sc]["text"] >= mean[sc]["tree"] - 0.10 for sc in vb}
    for sc, t in (("s1", t1), ("s2", t2)):
        if t["lines"].get("a") is not a_ok[sc]:
            die(4, "table-%s.json line (a) = %s but the scores say %s" % (sc, t["lines"].get("a"), a_ok[sc]))

    # the other lines must read as they did when these texts were written
    want1 = {"b": True, "c": True, "d": True}
    want2 = {"b": True, "c": True, "d": True, "e": False, "f": True}
    for sc, t, want in (("s1", t1, want1), ("s2", t2, want2)):
        for k, v in want.items():
            if t["lines"].get(k) is not v:
                die(4, "scene %s line (%s) reads %s, the texts were written for %s" % (sc, k, t["lines"].get(k), v))
        if t["repaint"]["tree"] or t["repaint"]["text"] or t["M3"]["tree"] != 3 or t["M3"]["text"] != 3:
            die(4, "scene %s: the look rows changed (%s, %s)" % (sc, t["M3"], t["repaint"]))

    if not all(a_ok.values()):
        print("finish1400: line (a) misses (text-only mean lower than the tree request's by more than 0.10):")
        for sc in ("s1", "s2"):
            print("  scene %s: tree request %s mean %.2f, text-only %s mean %.2f, line (a) %s" % (
                sc, trio(vb[sc]["tree"], "%g"), mean[sc]["tree"], trio(vb[sc]["text"], "%g"), mean[sc]["text"],
                "holds" if a_ok[sc] else "MISSES"))
            if not a_ok[sc]:
                for i, s in enumerate(SEEDS):
                    if vb[sc]["text"][i] < vb[sc]["tree"][i]:
                        print("    seed %d: tree request %g, text-only %g; pair %s/pairs/%s-tree-vs-text-s%d.mp4; look sheet %s/look/%s-s%d*.jpg"
                              % (s, vb[sc]["tree"][i], vb[sc]["text"][i], RDEF, sc, s, RDEF, sc, s))
        sys.exit(3)

    # figures
    m5 = rows_after(r2, "M5 still-pixel flicker")
    m6 = rows_after(r2, "M6 background kept")
    if abs(m5["tree"][1] - t2["M5"]["tree"]) > 0.002 or abs(m5["text"][1] - t2["M5"]["text"]) > 0.002:
        die(4, "the M5 rows of ROWS-s2.txt differ from table-s2.json")
    if abs(m6["tree"][1] - t2["M6"]["tree"]) > 0.002 or abs(m6["text"][1] - t2["M6"]["text"]) > 0.002:
        die(4, "the M6 rows of ROWS-s2.txt differ from table-s2.json")
    e_ratio = t2["M5"]["text"] / t2["M5"]["tree"]
    if e_ratio < 1.03:
        die(4, "line (e) ratio %.3f is under 1.03 but the table says it misses" % e_ratio)
    part = {}
    for arm in ("tree", "text"):
        for p in ("24-120", "120-200", "200-242"):
            try:
                v = [sf["s2-ex5w-10-%s-s%d" % (arm, s)]["parts"][p] for s in SEEDS]
            except KeyError as e:
                die(4, "signflick-s2.json lacks %s" % e)
            part[arm, p] = (v, sum(v) / 3.0)
    ps1, pc1 = first_pass(r1)
    ps2, pc2 = first_pass(r2)
    rc1, rc2 = reconcile(r1), reconcile(r2)
    M2 = {sc: t["M2"] for sc, t in (("s1", t1), ("s2", t2))}
    b = {sc: (M2[sc]["text"]["M2w"] / M2[sc]["tree"]["M2w"], M2[sc]["text"]["M2s"] / M2[sc]["tree"]["M2s"]) for sc in M2}
    sec = {sc: t["seconds"] for sc, t in (("s1", t1), ("s2", t2))}
    d = {sc: t["M4"]["moved"] for sc, t in (("s1", t1), ("s2", t2))}
    v1t, v1x = trio(vb["s1"]["tree"], "%g"), trio(vb["s1"]["text"], "%g")
    v2t, v2x = trio(vb["s2"]["tree"], "%g"), trio(vb["s2"]["text"], "%g")
    n_ex = sum(1 for k, w in where.items() if w == "exabox")
    n_bl = sum(1 for k, w in where.items() if w == "blx04")
    jl = ", ".join(sorted(jobs))
    scored = "%d clips on exabox (Slurm jobs %s, each at most 30 minutes) and %d on blx04's scoring places, all through fasth3-score" % (n_ex, jl, n_bl)
    s2_where = "; ".join("%s s%d on %s" % ("tree request" if a == "tree" else "text-only", s,
                                           where.get("s2-ex5w-10-%s-s%d" % (a, s), "blx04"))
                         for a in ("tree", "text") for s in SEEDS)
    P = RDEF + "/pairs/"
    read_e = ("frames 24-120 %.2f tree request and %.2f text-only, frames 200-242 %.2f and %.2f; the gap sits in frames 120-200, "
              "while the customer crosses the sign: %.2f and %.2f (seed 43: %.2f and %.2f)") % (
        part["tree", "24-120"][1], part["text", "24-120"][1], part["tree", "200-242"][1], part["text", "200-242"][1],
        part["tree", "120-200"][1], part["text", "120-200"][1], part["tree", "120-200"][0][1], part["text", "120-200"][0][1])

    # 1. the note ROWS motion2-vbench s2
    vbn = (
        "ROWS motion2-vbench s2 (ex5w, the store picture with this task's own prompt, the customer walks out to the right; "
        "ErosMax v1t 8 small + 3 full LCM forwards, 10 s, 1344x768, seeds 42/43/44, same noise in both arms; export x264 "
        "veryfast crf 17 mbtree=0 raw): VBench dynamic_degree 6 of 6 scores in. Tree request (MINIMAX_H3_PROMPT_KEYFRAMES=1): "
        "s42 %g, s43 %g, s44 %g, mean %.2f. Text-only (=0): s42 %g, s43 %g, s44 %g, mean %.2f. Line (a) holds (text-only %.2f "
        "against %.2f; it misses when lower by more than 0.10). Verdict of scene 2 by RULE-MOTION2.txt (sha256 c1afe0c03a21..., "
        "written before the first clip): MISSES on line (e) only: still-pixel flicker of the shop sign (perframe.py, "
        "BOX=600,16,440,80, MARGIN=16) text-only %.3f against tree request %.3f grey levels, x%.3f (it misses at x1.03 or more). "
        "The other lines hold: (b) frame difference %.2f against %.2f grey levels a frame (x%.2f), subject window %.2f against "
        "%.2f; (c) the customer walks out to the right on 3 of 3 seeds in both arms, no clip repainted or cut; (d) detail on "
        "the moved window (BOX=376,112,184,224, MARGIN=16) %.2f against %.2f; (f) background kept (bgkept.py kept_min) %.3f "
        "against %.3f. Coordinator's decision of 03:20 PST 12-06 on line (e): the miss is read as the walking customer's "
        "head passing the sign window (sign flicker by part of the clip: %s), and the text-only default stays as it is on "
        "ltx-rt. Line (a) holds on both scenes (scene 1: 1.00 against 1.00), so one note goes to sulphur. Seconds a clip: "
        "text-only %.2f, tree request %.2f (task #1380: 14.19 and 14.75). Limits: three seeds, an AI look, the prompt of this "
        "scene is this task's own, no TT Console clip exists for this scene. Scored: %s. Rows: %s/ROWS-s2.txt; pairs (tree "
        "request left, text-only right): %ss2-tree-vs-text-s42.mp4, -s43.mp4, -s44.mp4."
    ) % (tuple(vb["s2"]["tree"]) + (mean["s2"]["tree"],) + tuple(vb["s2"]["text"]) + (mean["s2"]["text"],)
         + (mean["s2"]["text"], mean["s2"]["tree"], t2["M5"]["text"], t2["M5"]["tree"], e_ratio,
            M2["s2"]["text"]["M2w"], M2["s2"]["tree"]["M2w"], b["s2"][0], M2["s2"]["text"]["M2s"], M2["s2"]["tree"]["M2s"],
            d["s2"]["text"], d["s2"]["tree"], t2["M6"]["text"], t2["M6"]["tree"], read_e,
            sec["s2"]["text"], sec["s2"]["tree"], s2_where, RDEF, P))

    # 2. the one reply to sulphur
    sul = (
        "Nothing to change on your side: keep sending MINIMAX_H3_PROMPT_KEYFRAMES=0 (text-only prompt) for ErosMax 8 + 3 "
        "start-picture jobs. We checked that default on two scenes with real motion, which the hedgehog scene could not "
        "answer (its motion score was 0 for every clip). Three seeds a scene, same noise in both arms, 10 s 1344x768, "
        "ltx-rt 4357e651603e on blx04, rule written before the first clip.\n"
        "Rows, text-only against the tree's request (picture in the prompt, =1):\n"
        "Scene 1 (woman and yak, the prompt asks for a camera orbit): VBench dynamic_degree %s against %s; frame difference "
        "%.2f against %.2f grey levels a frame; the camera moves around them on 3 of 3 seeds in both, no clip repainted or "
        "cut; detail on the moved yak-fur window %.2f against %.2f; %.2f s against %.2f s a clip. It holds on every line.\n"
        "Scene 2 (store picture, a customer walks out to the right; our own prompt): dynamic_degree %s against %s; frame "
        "difference %.2f against %.2f; the customer walks out on 3 of 3 seeds in both, no clip repainted or cut; detail on "
        "the moved window %.2f against %.2f; background kept %.3f against %.3f; %.2f s against %.2f s a clip. One line "
        "misses: the flicker of the shop sign's still pixels, %.3f against %.3f grey levels (x%.3f; the rule's limit is "
        "under x1.03). We read that miss as the walking customer's head passing the sign window, not as a less steady "
        "sign: by part of the clip the sign reads %.2f against %.2f on frames 24-120 and %.2f against %.2f on frames "
        "200-242, and the gap sits in frames 120-200, while the customer crosses it (%.2f against %.2f, seed 43 %.2f "
        "against %.2f). The default stays as it is.\n"
        "Limits: three seeds a scene, an AI look, the motion score is 0 or 1 a clip, scene 2's prompt is ours, and no TT "
        "Console clip exists for these scenes.\n"
        "Pairs (tree request left, text-only right): %s (s1-tree-vs-text-s42.mp4 ... s2-tree-vs-text-s44.mp4); rows: "
        "%s/ROWS-s1.txt and ROWS-s2.txt. The off switch is MINIMAX_H3_PROMPT_KEYFRAMES=1.\n"
        "[Authored by AI]"
    ) % (v1x, v1t, M2["s1"]["text"]["M2w"], M2["s1"]["tree"]["M2w"], d["s1"]["text"], d["s1"]["tree"],
         sec["s1"]["text"], sec["s1"]["tree"],
         v2x, v2t, M2["s2"]["text"]["M2w"], M2["s2"]["tree"]["M2w"], d["s2"]["text"], d["s2"]["tree"],
         t2["M6"]["text"], t2["M6"]["tree"], sec["s2"]["text"], sec["s2"]["tree"],
         t2["M5"]["text"], t2["M5"]["tree"], e_ratio,
         part["text", "24-120"][1], part["tree", "24-120"][1], part["text", "200-242"][1], part["tree", "200-242"][1],
         part["text", "120-200"][1], part["tree", "120-200"][1], part["text", "120-200"][0][1], part["tree", "120-200"][0][1],
         P, RDEF)
    if len(sul) > 3900:
        die(4, "the reply to sulphur has %d characters (limit 4,000)" % len(sul))

    # 3. the note ROWS sulphur-note motion2
    srow = (
        "ROWS sulphur-note motion2: one reply sent to sulphur on note 225e7f3275c94fe1, after the VBench rows of both "
        "scenes (line (a) holds on both: scene 1 text-only %.2f against %.2f, scene 2 %.2f against %.2f): keep "
        "MINIMAX_H3_PROMPT_KEYFRAMES=0 for ErosMax 8 + 3 start-picture jobs, nothing to change on serving's side; with "
        "both scenes' rows, the line (e) miss on scene 2 (sign flicker %.3f against %.3f, x%.3f) and its read (the walking "
        "customer's head passing the sign window: %s), and the pairs path %s. No TT Console clip exists for these scenes. "
        "Limits: three seeds, an AI look, scene 2's prompt is this task's own."
    ) % (mean["s1"]["text"], mean["s1"]["tree"], mean["s2"]["text"], mean["s2"]["tree"],
         t2["M5"]["text"], t2["M5"]["tree"], e_ratio, read_e, P)

    # 4. evidence for the obligation
    rec = (
        "task #1400 done: the text-only prompt default of ErosMax 8 + 3 start-picture jobs checked on two scenes with real "
        "motion, three seeds, same noise, rule first (blx04 jobs 247 and 248). Scene 1 (camera orbit) holds every line: "
        "dynamic_degree %s text-only against %s tree request, frame difference x%.2f, detail %.2f against %.2f. Scene 2 (a "
        "customer walks out) holds (a) %s against %s, (b) x%.2f, (c), (d) %.2f against %.2f and (f) background kept %.3f "
        "against %.3f; line (e) misses (sign flicker %.3f against %.3f, x%.3f), read by the coordinator's decision of 03:20 "
        "PST 12-06 as the customer's head passing the sign window; the default stays, one note sent to sulphur. Rows: "
        "%s/ROWS-s1.txt, ROWS-s2.txt; pairs: %s"
    ) % (v1x, v1t, b["s1"][0], d["s1"]["text"], d["s1"]["tree"], v2x, v2t, b["s2"][0], d["s2"]["text"], d["s2"]["tree"],
         t2["M6"]["text"], t2["M6"]["tree"], t2["M5"]["text"], t2["M5"]["tree"], e_ratio, RDEF, P)

    # 5. the chat message
    msg = "\n".join([
        "ErosMax 8 + 3 start-picture clips on two scenes with real motion (task #1400): the text-only prompt "
        "(MINIMAX_H3_PROMPT_KEYFRAMES=0, the default on ltx-rt) against the tree's request with the picture in the prompt (=1).",
        "",
        "Verdict, by the rule written before the first clip:",
        "- Scene 1 (woman and yak, the prompt asks for a camera orbit): text-only holds on every line.",
        "- Scene 2 (store picture, a customer walks out to the right; this task's own prompt): text-only holds on every line "
        "but (e), the flicker of the shop sign. The coordinator's decision of 03:20 PST 12-06 reads that miss as the walking "
        "customer's head passing the sign window, so the default stays.",
        "- No code or serving change. One note went to sulphur: keep sending the key as it does now. The off switch is "
        "MINIMAX_H3_PROMPT_KEYFRAMES=1.",
        "",
        "Rows, tree request / text-only, seeds 42, 43, 44, same noise in both arms. ErosMax v1t, 10 s, 1344x768, 8 small + 3 "
        "full LCM forwards, learned upscaler, ltx-rt %s, blx04 jobs 247 and 248." % COMMIT,
        "",
        "Scene 1",
        "- (a) VBench dynamic_degree (0 or 1 a clip): %s / %s. Holds (misses when the mean is lower by more than 0.10)." % (v1t, v1x),
        "- (b) frame difference, grey levels a frame: %.2f / %.2f (x%.2f); subject window %.2f / %.2f (x%.2f). Holds (misses under x0.80)."
        % (M2["s1"]["tree"]["M2w"], M2["s1"]["text"]["M2w"], b["s1"][0], M2["s1"]["tree"]["M2s"], M2["s1"]["text"]["M2s"], b["s1"][1]),
        "- (c) look: the camera moves around them on 3 of 3 seeds in both arms; no clip repainted or cut. Holds.",
        "- (d) detail on the yak-fur window, moved with the fur (perframe.py, BOX=780,240,220,300, MARGIN=16): %.2f / %.2f. "
        "Holds (misses when lower by more than 0.3)." % (d["s1"]["tree"], d["s1"]["text"]),
        "- First pass between the arms (luma): PSNR %s dB, PCC %s. These are two different clips of one scene: the figures "
        "say how far apart the arms land, not which is better." % (trio(ps1, "%.1f"), trio(pc1, "%.2f")),
        "- Seconds a clip: %.2f / %.2f." % (sec["s1"]["tree"], sec["s1"]["text"]),
        "",
        "Scene 2",
        "- (a) dynamic_degree: %s / %s. Holds." % (v2t, v2x),
        "- (b) frame difference: %.2f / %.2f (x%.2f); subject window %.2f / %.2f (x%.2f). Holds."
        % (M2["s2"]["tree"]["M2w"], M2["s2"]["text"]["M2w"], b["s2"][0], M2["s2"]["tree"]["M2s"], M2["s2"]["text"]["M2s"], b["s2"][1]),
        "- (c) look: the customer walks out to the right on 3 of 3 seeds in both arms; no clip repainted or cut. Holds.",
        "- (d) detail on the moved window (perframe.py, BOX=376,112,184,224, MARGIN=16): %.2f / %.2f. Holds." % (d["s2"]["tree"], d["s2"]["text"]),
        "- (e) still-pixel flicker of the shop sign (perframe.py, BOX=600,16,440,80, MARGIN=16), grey levels: %s (mean %.3f) / "
        "%s (mean %.3f), x%.3f. Misses (the limit is under x1.03). By part of the clip: frames 24-120 %.2f / %.2f; frames "
        "200-242 %.2f / %.2f; frames 120-200, while the customer crosses the sign, %.2f / %.2f (seed 43: %.2f / %.2f). The "
        "sign itself slides at most 4 px in every clip."
        % (trio(m5["tree"][0], "%.2f"), t2["M5"]["tree"], trio(m5["text"][0], "%.2f"), t2["M5"]["text"], e_ratio,
           part["tree", "24-120"][1], part["text", "24-120"][1], part["tree", "200-242"][1], part["text", "200-242"][1],
           part["tree", "120-200"][1], part["text", "120-200"][1], part["tree", "120-200"][0][1], part["text", "120-200"][0][1]),
        "- (f) background kept (bgkept.py kept_min): %s (mean %.3f) / %s (mean %.3f). Holds (misses when lower by more than 0.05)."
        % (trio(m6["tree"][0], "%.3f"), t2["M6"]["tree"], trio(m6["text"][0], "%.3f"), t2["M6"]["text"]),
        "- First pass between the arms: PSNR %s dB, PCC %s." % (trio(ps2, "%.1f"), trio(pc2, "%.2f")),
        "- Seconds a clip: %.2f / %.2f." % (sec["s2"]["tree"], sec["s2"]["text"]),
        "",
        "Seconds: means of 2 timed clips an arm (each arm's first clip is the warm-up), read from this task's own blx04 jobs, "
        "not a speed test. Beside task #1380 (hedgehog, same shape and recipe): 14.75 / 14.19. This shape has no stream target.",
        "Reconcile (seconds a forward x forwards + stages = the clip):",
        "- scene 1 tree request: " + rc1["tree"],
        "- scene 1 text-only: " + rc1["text"],
        "- scene 2 tree request: " + rc2["tree"],
        "- scene 2 text-only: " + rc2["text"],
        "- Residue: the small forward is the median of forwards 2 to 8 of pass 1, and those seven sum to a little less than "
        "7 times their median. The full pass adds up exactly.",
        "",
        "Export of every clip measured: x264 veryfast crf 17 mbtree=0 from the lossless frames, raw, the same for both arms.",
        "",
        "The 10Eros-Max card (%s, read 12-06) beside what we run:" % CARD,
        "- First pass \"around 0.4-0.6\" MP: 896x512 = 0.46 MP. Same.",
        "- \"LCM/simple, 8-12 steps\": 8 LCM forwards. Same.",
        "- \"Using an upscale pass like in the workflows is still optimal\": two passes with the learned upscaler, 3 full "
        "forwards at 1344x768. Same.",
        "- \"10% VSA sparsity or 13% SLA sparsity on all blocks\": we run full attention (serving's switch H3_SOL_ATTN=0). "
        "Not an arm here: the workflow's sparse node is CUDA only and its own note says bypassing it is better on ErosMax "
        "(task #1342's read).",
        "- The card does not state the final size, the shift, the second pass, the upscaler file or the prompt format. "
        "Those come from the workflow it links, as task #1342 read it: 3 LCM forwards at denoise 0.3, shift 12 / 3, and a "
        "text-only prompt with the picture as guide at frame 0. The text-only prompt is the arm tested here; the rest is "
        "what both arms run. Its steps after the decode (super resolution x1.3, film grain) are not run: they are outside the model.",
        "",
        "Sources: the card above is the model's own page (it names no paper); the workflow file through task #1342's read, "
        "not read again here. Measures: chat-run's perframe.py and bgkept.py, read only; the first pass, the frame difference "
        "and the sign flicker by part of the clip are this task's own scripts; VBench dynamic_degree through fasth3-score (%s)." % scored,
        "",
        "Limits: three seeds a scene; an AI look, not a person's; scene 2's prompt is this task's own; no TT Console clip "
        "exists for these scenes; dynamic_degree is 0 or 1 a clip; audio was not measured (the rule has no audio line).",
        "",
        "Pairs (tree request left, text-only right): %s" % P,
        "Rows: %s/ROWS-s1.txt and %s/ROWS-s2.txt" % (RDEF, RDEF),
    ])

    cells = {
        "rule-first": "RULE-MOTION2.txt (sha256 c1afe0c03a21..., 01:35 PST 12-06) and its addition 1 (sha256 2411230eee84..., 01:55 PST) were hashed and posted before the first clip.",
        "scenes": "Scene 1 is case ex6 (woman and yak, the case's own prompt asks for a camera orbit); scene 2 is the store picture of case ex5 with this task's own prompt (the customer walks out to the right).",
        "render-scene1": "blx04 job 247: 6 clips (2 arms x seeds 42, 43, 44), equal start noise per seed in both arms.",
        "render-scene2": "blx04 job 248: 6 clips, equal start noise per seed in both arms.",
        "rows-scene1": "ROWS-s1.txt: (b) x%.2f, (d) %.2f against %.2f, seconds %.2f text-only against %.2f tree request." % (b["s1"][0], d["s1"]["text"], d["s1"]["tree"], sec["s1"]["text"], sec["s1"]["tree"]),
        "rows-scene2": "ROWS-s2.txt: (b) x%.2f, (d) %.2f against %.2f, (e) x%.3f misses, (f) %.3f against %.3f, seconds %.2f against %.2f." % (b["s2"][0], d["s2"]["text"], d["s2"]["tree"], e_ratio, t2["M6"]["text"], t2["M6"]["tree"], sec["s2"]["text"], sec["s2"]["tree"]),
        "vbench-scene1": "dynamic_degree text-only %s against tree request %s: line (a) holds; note ROWS motion2-vbench s1 posted 03:51 PST 12-06." % (v1x, v1t),
        "vbench-scene2": "dynamic_degree text-only %s against tree request %s: line (a) holds; note ROWS motion2-vbench s2 posted." % (v2x, v2t),
        "pairs": "Six side-by-side pairs (tree request left, text-only right, labelled) under %s" % P,
        "look": "An AI look at 7 frames a clip and one strip a pair: the asked motion is there on 3 of 3 seeds in both arms on both scenes, no clip repainted or cut.",
        "verdict": "Scene 1 holds on every line. Scene 2 holds on (a), (b), (c), (d), (f) and misses (e); the coordinator's decision of 03:20 PST 12-06 keeps the default.",
        "note-sulphur": "One reply sent to sulphur on note 225e7f3275c94fe1 with both scenes' rows, the (e) miss and its read, and the pairs path; note ROWS sulphur-note motion2 posted.",
        "hand-off": "This hand-off; the receipt of obligation o497 is filed.",
    }
    res = {
        "status": "done",
        "summary": (
            "The text-only prompt default of ErosMax 8 + 3 start-picture jobs was checked on two scenes with real motion, three "
            "seeds each from the same noise, by a rule hashed before the first clip. Scene 1 (camera orbit) holds on every line: "
            "dynamic_degree %s text-only against %s tree request, frame difference x%.2f, detail %.2f against %.2f. Scene 2 (a "
            "customer walks out) holds on (a) %s against %s, (b) x%.2f, (c), (d) and (f), and misses line (e), the sign flicker "
            "(%.3f against %.3f, x%.3f); the coordinator's decision of 03:20 PST 12-06 reads that as the customer's head passing "
            "the sign window and keeps the default. One note went to sulphur; no code changed. Seconds a clip: %.2f and %.2f "
            "text-only against %.2f and %.2f for the tree request. The default was already on, so there is nothing to turn on; "
            "the off switch is MINIMAX_H3_PROMPT_KEYFRAMES=1."
        ) % (v1x, v1t, b["s1"][0], d["s1"]["text"], d["s1"]["tree"], v2x, v2t, b["s2"][0],
             t2["M5"]["text"], t2["M5"]["tree"], e_ratio, sec["s1"]["text"], sec["s2"]["text"], sec["s1"]["tree"], sec["s2"]["tree"]),
        "message": msg,
        "outcome": "kept",
        "no_push": "measurement only, no code change",
        "cells": cells,
        "artifacts": [RDEF + "/ROWS-s1.txt", RDEF + "/ROWS-s2.txt", RDEF + "/RULE-MOTION2.txt", RDEF + "/RULE-MOTION2-ADDITION1.txt",
                      RDEF + "/pairs/", RDEF + "/look/", RDEF + "/table-s1.json", RDEF + "/table-s2.json", RDEF + "/signflick-s2.json",
                      "/home/smarton/fasth3/tt-metal/tt-project/t1400/"],
        "metrics": {
            "s1_dynamic_degree_tree": vb["s1"]["tree"], "s1_dynamic_degree_text": vb["s1"]["text"],
            "s2_dynamic_degree_tree": vb["s2"]["tree"], "s2_dynamic_degree_text": vb["s2"]["text"],
            "s1_frame_diff_ratio": round(b["s1"][0], 3), "s2_frame_diff_ratio": round(b["s2"][0], 3),
            "s1_detail_moved_tree": d["s1"]["tree"], "s1_detail_moved_text": d["s1"]["text"],
            "s2_detail_moved_tree": d["s2"]["tree"], "s2_detail_moved_text": d["s2"]["text"],
            "s2_sign_flicker_tree": t2["M5"]["tree"], "s2_sign_flicker_text": t2["M5"]["text"], "s2_sign_flicker_ratio": round(e_ratio, 3),
            "s2_background_kept_tree": t2["M6"]["tree"], "s2_background_kept_text": t2["M6"]["text"],
            "s1_seconds_tree": sec["s1"]["tree"], "s1_seconds_text": sec["s1"]["text"],
            "s2_seconds_tree": sec["s2"]["tree"], "s2_seconds_text": sec["s2"]["text"],
        },
        "tried": [{"title": "text-only prompt (MINIMAX_H3_PROMPT_KEYFRAMES=0) for ErosMax 8 + 3 start-picture jobs on two motion scenes",
                   "outcome": "kept",
                   "result": "scene 1 holds every line; scene 2 misses only line (e), sign flicker x%.3f, read as the customer's head passing the sign window" % e_ratio}],
        "context_gaps": [],
        "followups": [],
    }
    os.makedirs(OUT, exist_ok=True)
    for name, text in (("vbench-s2.txt", vbn), ("sulphur.txt", sul), ("sulphur-rows.txt", srow), ("receipt.txt", rec)):
        with open(os.path.join(OUT, name + ".tmp"), "w") as f:
            f.write(text)
        os.replace(os.path.join(OUT, name + ".tmp"), os.path.join(OUT, name))
    with open(os.path.join(OUT, "result.json.tmp"), "w") as f:
        json.dump(res, f, indent=1)
    os.replace(os.path.join(OUT, "result.json.tmp"), os.path.join(OUT, "result.json"))
    print("finish1400: texts written to %s (reply to sulphur %d characters, note %d, message %d)" % (OUT, len(sul), len(vbn), len(msg)))


if __name__ == "__main__":
    main()
