"""finish2_1524.py: task 1524, after host1524c's swap units (x:lx-fl, x:lxr-fl). Text only, no decode, no device.

The rule below was written on 2026-12-08 16:27 EST, before either x row existed.
Numbers are full-range grey levels at frame 0 under the TV-range copy of the cover-cropped first picture, authors'
VAE decoder on CPU. YFL / YREF: each clip behind its own path's clean rows of the picture. X1: the ref2va path's rows
in front of the fl2va clip (lx-fl). X2: the fl2va path's rows in front of the ref2va clip (lxr-fl).
BIAS: the fl2va path stretches first.jpg (1920x1088) to 1344x768 and the ref2va path and the measure cover-crop it; the
stretched picture is 0.22 darker over the measured area, so a frame 0 that shows the fl2va rows reads 0.22 too dark.
  rows share  R = ((X1 - yfl) + (YREF - x2)) / 2      carry share K = ((x2 - yfl) + (YREF - X1)) / 2
  (yfl = YFL - BIAS, x2 = X2 - BIAS; R + K = YREF - yfl)
  CASE C (the ref2va path's rows of the picture): R <= -1.0 and K > -0.6
  CASE A (the authors' decoder carries the darker frames into frame 0): K <= -1.0 and R > -0.6
  CASE M (both): anything else
  not mechanical: a row is missing, X1 or X2 outside -8..+2, or the two orders of the rows share differ by over 1.0.
Usage: finish2_1524.py            prints the numbers and the case; writes ROWS-host.txt, REPLY2-sulphur.txt and
                                  result.final.json when mechanical
       finish2_1524.py --id ID    after the reply went: puts the note id into result.final.json and NOTES.md"""
import json
import os
import re
import shutil
import sys

HERE = os.environ.get("FINISH1524_DIR") or os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("FINISH1524_SRC") or "/home/smarton/fasth3/data/t1524/host/host1524.txt"
YFL, YREF, BIAS = -0.77, -2.68, -0.22
FINAL = os.path.join(HERE, "result.final.json")

if sys.argv[1:2] == ["--id"]:
    nid = sys.argv[2]
    text = open(FINAL).read()
    assert "{{ID}}" in text, "result.final.json has no {{ID}} left"
    open(FINAL, "w").write(text.replace("{{ID}}", nid))
    case = json.load(open(FINAL))["metrics"]["case"]
    with open(os.path.join(HERE, "NOTES.md"), "a") as f:
        f.write("\nSecond reply to sulphur sent: note %s (REPLY2-sulphur.txt), case %s; result.final.json is the "
                "hand-off.\n" % (nid, case))
    print("id %s set; case %s" % (nid, case))
    sys.exit(0)

lines = open(SRC).read().splitlines()


def row(kind, arm):
    pat = re.compile(r"^\(%s\) %s, authors' decode on CPU .*frames 0-16 under the picture: (.*)$" % (kind, re.escape(arm)))
    hit = [m for m in map(pat.match, lines) if m]
    return [float(v) for v in hit[-1].group(1).split()] if hit else None


x1r, x2r, one = row("x", "lx-fl"), row("x", "lxr-fl"), row("one", "lx-fl")
print("x:lx-fl  (ref2va rows + the fl2va clip) frames 0-8:", (x1r or [])[:9])
print("x:lxr-fl (fl2va rows + the ref2va clip) frames 0-8:", (x2r or [])[:9])
print("one:lx-fl (1 latent alone, not used for the case):", one)
if not (x1r and x2r):
    print("NOT MECHANICAL: an x row is missing. Read the last 20 lines and the first error line of "
          "tt-project/state/runs/5824/host1524c.log; a unit can be run again with `ttp detach host1524d --cores 4 -- "
          "bash tt-project/t1524/host1524.sh <unit>`.")
    sys.exit(3)
X1, X2 = x1r[0], x2r[0]
yfl, x2 = YFL - BIAS, X2 - BIAS
r1, r2, k1, k2 = X1 - yfl, YREF - x2, x2 - yfl, YREF - X1
R, K = (r1 + r2) / 2, (k1 + k2) / 2
print("yfl %.2f  YREF %.2f  X1 %.2f  x2 %.2f | rows share %.2f (%.2f, %.2f)  carry share %.2f (%.2f, %.2f)  sum %.2f"
      % (yfl, YREF, X1, x2, R, r1, r2, K, k1, k2, R + K))
if not (-8 < X1 < 2 and -8 < X2 < 2) or abs(r1 - r2) > 1.0:
    print("NOT MECHANICAL: out of the rule's bounds (see the docstring). Judge by hand at the standard tier.")
    sys.exit(3)
case = "C" if (R <= -1.0 and K > -0.6) else "A" if (K <= -1.0 and R > -0.6) else "M"
print("CASE", case)
shutil.copyfile(SRC, os.path.join(HERE, "ROWS-host.txt"))


def dk(v):
    return "%.1f levels darker" % -v if v <= -0.05 else "%.1f levels brighter" % v if v >= 0.05 else "the same"


HEAD = ("Short answer: yes, with references frame 0 is darker than the start picture: 3 to 5 grey levels on base H3 once "
        "the TV range is allowed for (your clips 4.5 to 5.6 by the same read), against 1.2 to 1.6 without references. ")
ENC = (" The two paths do not encode the same pixels the same way: references go through vae.encode_clip on a "
       "cover-cropped picture, first + last keyframes through vae.encode_clips on a stretched one (first.jpg is "
       "1920x1088).")
if case == "C":
    short = HEAD + ("Most of what references add at frame 0 comes with how the references path encodes the start "
                    "picture: its latent decodes %s than the first + last path's latent of the same picture, in the "
                    "authors' decoder too. Whether that encode is ours to fix or the authors' own way is the first "
                    "check of a FastH3 follow-up; nothing to change in serving." % dk(R))
    unk = "which part of the references path's encode carries it, and whether the authors' code encodes it the same; "
elif case == "A":
    short = HEAD + ("No single stage of ours drops it at frame 0. It is the first frame of a darkening that the "
                    "references path puts on the whole clip: the VAE decoder looks ahead and carries the darker frames "
                    "behind frame 0 into it (%s, in the authors' decoder too)." % dk(K))
    unk, ENC = "", ""
else:
    short = HEAD + ("What references add at frame 0 has two parts: the references path's latent of the start picture "
                    "decodes %s than the first + last path's latent of the same picture, and the VAE decoder, which "
                    "looks ahead, carries the darker frames behind frame 0 into it (%s); both in the authors' decoder "
                    "too. The first is ours to check and is handed on as a FastH3 follow-up." % (dk(R), dk(K)))
    unk = "why the references path's latent of the picture decodes darker; "
host = ("The authors' VAE on CPU gives the same on the same latents: -0.6 without references, -2.7 with them (our device "
        "decode is 0.3 to 0.4 darker than it on both). Swapping only the start picture's latent between the two clips, "
        "in the authors' decoder: the references path's latent in front of the no-references clip reads %.1f, the "
        "first + last path's latent in front of the references clip %.1f. So of the %.1f levels between the two, %.1f "
        "come with the references path's latent of the picture and %.1f with the frames behind it.%s"
        % (X1, x2, abs(YREF - yfl), abs(R) if R < 0 else -R, abs(K) if K < 0 else -K, ENC))
reply = """Second answer on the frame-0 luma offset (FastH3 task #1524): the loss per stage.

%s

1. Runs: three blx04 jobs on base H3, ex4, seed 44, 10 s, 1344x768, same noise within a job, tree commit https://github.com/tenstorrent/tt-metal/commit/bb3645e89ac9, which is on origin/ltx-rt. Frame 0 of the exported clip against the TV-range copy of first.jpg, full-range levels (your read's mean in brackets):
- LightX2V first + last, no references: -1.4 (-2.7); first only -1.8 (-3.1). Both are 0.2 too dark as read: this path stretches the picture, the read cover-crops it.
- LightX2V references adapter: sheet + first + last -4.0 (-5.2); first + last, no sheet -3.7 (-4.9); sheet + first -4.9 (-6.1)
- HyperFlow 8 steps on the references transformer: sheet + first + last -3.9 (-5.1); first + last, no sheet -3.1 (-4.3)
Your clips read -4.5 to -5.6 the same way.

2. Per stage at frame 0:
- export (x264 crf 17, yuv420p): 0.1 or less.
- the model's first latent against the picture's own latent: -0.3 (LightX2V first + last), -0.6 (first only), -0.4 to -1.65 with references.
- the decode with the picture's own latent put at frame 0: -0.9 without references, -2.7 to -3.2 with them. %s

3. After frame 0 (frames 1, 2, 4, 8 under the picture): LightX2V first + last without references -0.9, -0.8, -0.4, -0.1; LightX2V references adapter, first + last -4.6, -5.7, -7.9, -14.5, and -40 at frame 24; HyperFlow on the references transformer -4.3 to -5.6 at frame 1, then flat at -5.8 to -6.6. With references frame 0 is the brightest frame of the clip. For LightX2V this looks like the dimming FastH3 task #1313 found in the authors' code on CPU too (there without an anchored first frame).

4. Your read: nothing to change for the TV range, but ffmpeg's default yuv420p to rgb24 conversion reads 1.26 levels low (ffmpeg 4.4.2); with -sws_flags accurate_rnd+full_chroma_int it reads 0.00. That is the constant 1.2 between your mean and the stored-Y read. Add the flag, or take 1.2 to 1.3 off your offsets.

5. Not known: %swhether the authors' code on CPU falls the same after frame 0 with references plus an anchored first frame (a CPU reference render is handed on as a follow-up); HyperFlow sheet + first was not rendered; one scene, one seed. No code changed. Rows and scripts: tt-project/t1524/NOTES.md and ROWS-*.txt in FastH3's tree.

[Authored by AI]
""" % (short, host, unk)
print("reply: %d characters" % len(reply))
if len(reply) >= 4000:
    print("NOT MECHANICAL: the reply is over 4,000 characters; shorten point 3 by hand.")
    sys.exit(3)
open(os.path.join(HERE, "REPLY2-sulphur.txt"), "w").write(reply)

res = json.load(open(os.path.join(HERE, "result.draft.json")))
nums = "fl2va rows in front of the fl2va clip %.2f, ref2va rows in front of the ref2va clip %.2f; swapped: ref2va rows in " \
       "front of the fl2va clip %.2f, fl2va rows in front of the ref2va clip %.2f" % (yfl, YREF, X1, x2)
cause = {"C": "the stage that loses most of it is the references path's encode of the start picture: its latent of the "
              "picture decodes %s than the first + last path's latent (carry of the darker frames behind it by the "
              "decoder: %s)" % (dk(R), dk(K)),
         "A": "no stage of our pipeline loses it at frame 0: the VAE decoder looks ahead and carries the darker frames "
              "behind frame 0 into it (%s; the references path's latent of the picture: %s)" % (dk(K), dk(R)),
         "M": "two parts: the references path's latent of the start picture decodes %s than the first + last path's, "
              "and the decoder carries the darker frames behind frame 0 into it (%s)" % (dk(R), dk(K))}[case]
res["summary"] = (
    "Yes: with references, frame 0 is darker than the start picture once the TV range is allowed for. On base H3 (ex4, "
    "seed 44, 10 s, 1344x768, same noise, tree https://github.com/tenstorrent/tt-metal/commit/bb3645e89ac9, which is on "
    "origin/ltx-rt) the exported clip reads -3.7 (LightX2V references adapter, first + last), -4.0 (sheet + first + "
    "last), -4.9 (sheet + first), -3.1 and -3.9 (HyperFlow 8 steps on the references transformer) full-range grey "
    "levels under the TV-range copy of the picture, against -1.2 for first + last without references (-1.6 first "
    "only; both corrected by 0.2 for that path's stretched picture); sulphur's own clips read -4.5 to -5.6 the same "
    "way, and their rgb24 read adds a constant 1.2 to 1.3 that is ffmpeg's conversion. Step 1's line ('an offset is "
    "left if frame 0 reads more than 2 grey levels from the TV-range copy of the picture on still pixels') was met, so "
    "step 2 ran: blx04 broker jobs 184, 194 and 203, all rc 0. Per stage at frame 0: export 0.1 or less, the model's "
    "first latent -0.3 to -1.65, the device decode -0.3 to -0.4 against the authors' VAE on CPU, and the authors' "
    "decoder on the picture's own latent -0.6 without references but -2.7 with them (" + nums + "): " + cause + ". "
    "After frame 0 the references clips darken further (LightX2V -14.5 at frame 8, -40 at frame 24; HyperFlow flat at "
    "-6 to -8), which task #1313 has in the authors' code too for LightX2V. Sulphur has both replies (notes "
    "2109d1ed0157965d and {{ID}}); no code changed. Not known: whether the authors' code on CPU gives the same with "
    "references plus an anchored first frame (the follow-up), HyperFlow sheet + first (not rendered), other scenes "
    "and seeds, and sulphur's ffmpeg version.")
st = res["metrics"]["stage_levels"]
for k in ("authors_vae_still_of_picture", "following_latents_share", "anchor_encode"):
    st.pop(k, None)
st.update({"authors_vae_cpu_lxr-fl": YREF, "authors_vae_cpu_lx-fl": YFL, "device_minus_authors_lxr-fl": -0.26,
           "device_minus_authors_lx-fl": -0.36, "stretch_minus_crop_picture": BIAS,
           "authors_vae_cpu_lx-fl_against_its_stretched_picture": round(yfl, 2),
           "swap_ref2va_rows_before_fl2va_clip": X1, "swap_fl2va_rows_before_ref2va_clip": round(x2, 2),
           "rows_share": round(R, 2), "carry_share": round(K, 2)})
res["metrics"]["case"] = case
res["tried"][2] = {"title": "Authors' VAE on CPU on our own latents (own rows, and the picture's rows swapped between "
                            "the paths)", "outcome": "kept",
                   "result": nums + "; rows share %.2f, carry share %.2f; 1 latent alone and 7 x the picture's latent "
                             "decode 22 to 40 levels dark and are no measure" % (R, K)}
res["artifacts"] += ["tt-project/t1524/finish2_1524.py", "tt-project/t1524/result.final.json"]
f0 = res["followups"][0]
f0["spec"] = re.sub(r"the rest is the VAE decoder carrying.*?\{\{HOLD\}\}\)",
                    "the device decode -0.3 to -0.4 against the authors' VAE on CPU, and in the authors' decoder " + nums
                    + " (rows share %.2f, carry share %.2f)" % (R, K), f0["spec"], flags=re.S)
assert "{{" not in f0["spec"], "a placeholder is left in the first follow-up"
if case in ("C", "M"):
    res["followups"].append({
        "title": "continue: the references path's latent of the clip's own first frame decodes %s than the first + "
                 "last path's: find which part of its encode, smallest fix" % dk(R),
        "kind": "code",
        "spec": "Goal: make the references path's latent of a clip's own first (and last) frame decode as bright as the "
                "first + last path's latent of the same picture, or show that the authors' code encodes it the same. "
                "Belongs to obligation o569 (message id 3552); from task #1524.\n"
                "Finding (tt-project/t1524/NOTES.md, ROWS-host.txt, finish2_1524.py; tree bb3645e89ac9, which is on "
                "origin/ltx-rt; base H3, ex4, seed 44, 1344x768; full-range grey levels at frame 0 under the TV-range "
                "copy of the picture, authors' VAE decoder on CPU): " + nums + ". Loss per stage at frame 0: the "
                "ref2va path's rows of the picture %.2f, the decoder's carry of the darker frames behind them %.2f, "
                "the device decode against the authors' -0.26 to -0.36 on both paths, the model's first latent -0.3 "
                "to -1.65, export 0.1 or less.\n" % (R, K) +
                "Where: `encode_references` in models/tt_dit/pipelines/minimax_h3/references.py (called from "
                "`_call_ref2va` in models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py) encodes every reference "
                "picture, the clip's own first and last frame too, with `vae.encode_clip` after "
                "`prepare_keyframe_image(..., stretch=False)` (cover-crop); the fl2va path (`_encode_keyframes`) uses "
                "`vae.encode_clips` after `prepare_keyframe_image(..., stretch=(i == 0))`. first.jpg is 1920x1088, so "
                "the two paths see pictures that differ by a 0.8% squeeze (mean luma 0.22 apart); their rows differ by "
                "7% rms (cosine 0.9974).\n"
                "Steps: 1. Host only, through fasth3-cpu: encode the cover-cropped and the stretched first.jpg "
                "(/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg, read only) with the authors' "
                "VAE encoder on CPU (loaded as tt-project/t1524/host1524.py does) and compare with both paths' saved "
                "rows (/home/smarton/fasth3/data/t1524/lxr-fl/anchors.pt and lx-fl/anchors.pt); decode each in front "
                "of the same clip as host1524.py's `x` unit does. Say which of our two encodes leaves the authors' "
                "rows and whether that one decodes darker. 2. If `vae.encode_clip`'s rows are the ones that differ: "
                "the smallest fix is to encode references whose role is the clip's own first or last frame through "
                "the keyframe entry point (`vae.encode_clips`, as `_encode_keyframes` does); CPU tests; one blx04 "
                "broker job (at most 600 s, preemptable, never 1200) with arms lxr-fl and lx-fl from the same noise, "
                "frame 0 read as host1524.py's `off`; an independent review; landing on ltx-rt; a reply to sulphur "
                "with `ttp note --reply ab375718822603d0`. 3. If our rows equal the authors' for the same pixels: no "
                "code change; say so to sulphur the same way.\n"
                "Restrictions: runs under the exception of message id 2334 (LightX2V and HyperFlow on base H3); no "
                "ErosMax, Mystic or other variant clip and no old Eros clip is rendered, read or measured; device "
                "jobs only through blx04's broker, never on a box serving users; no speed measurement; CPU work on "
                "blx04 only through fasth3-cpu at nice 19; sulphur's and the chat's folders are read only."})
json.dump(res, open(FINAL, "w"), indent=1)
left = [k for k in re.findall(r"\{\{[A-Z]+\}\}", json.dumps(res)) if k != "{{ID}}"]
assert not left, "placeholders left: %s" % left
print("MECHANICAL: wrote REPLY2-sulphur.txt and result.final.json (case %s); next: send the reply, then --id" % case)
