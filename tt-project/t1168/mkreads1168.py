#!/usr/bin/env python3
"""Task #1168: writes reads1168.json (the by-eye lines under each pair: task #1150's, unchanged, plus this task's) and
sections1168.json (this task's page notes and text sections). The reads are an AI's reads of the stills named on the
page; nobody watched motion. Rerun, then mkpairs1168.py, then `page1168.sh table`."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AI = "AI read of the stills (nobody watched motion): "

reads = json.loads((HERE.parent / "t1150" / "reads1150.json").read_text())
mine = {
    # filled in by the run that reads the crops of each pair (pair name: lines)
    "m8-qkv-s44": [
        "RESULT (cell mystic8-qkv-s44): to_qkv at hifi2 alone does nothing on ErosMax + Mystic 8 at seed 44 by RULE.txt: no gain and no harm. Detail is 10% lower in "
        "B at frame 24 and 6% higher at frame 120 (mixed); static regions: text 2% lower, leaves 8% higher (no difference); brightness: B is 0.4 and 1.3 grey levels "
        "further from the start picture (small). The four off show no GAIN on this model and seed either (task 1150's pair own-m8-ex4), so there is no four-off gain "
        "for to_qkv to carry. Cost from the job records: 1.837 s a forward against 1.809 (+0.22 s on the 8-forward clip).",
        AI + "4x crops at frame 120: the hedgehog is equally soft in both arms (no eyelashes, the same fur); the sign's letters are equally soft, 'HOMNEL' a touch "
        "softer in B. B does not show more detail.",
        AI + "strip: the same scene and motion; the store sign backdrop turns into plant shelves by frame 121 in both arms. Frame-difference images: in the text "
        "window the letters' outlines are about as bright in both arms (B a touch brighter at frames 24 and 60, a touch dimmer at 120 and 180); the leaves window is "
        "dim in both. The temporal sign and flower crops (frames 120 to 127) are steady in both arms. These stills show no flicker in either arm.",
    ],
    "m8-qkv-off-s44": [
        "RESULT: for information (what the other three add on top of to_qkv, seed 44): no gain by RULE.txt. Detail is 9% higher in B at frame 24 and 18% at frame "
        "120 (small; the rule asks for 10% at both frames); static regions: text 16% higher in B, leaves 9% lower (small); brightness small. Cost from the job "
        "records: 2.292 s a forward against 1.837 (+3.64 s on the 8-forward clip).",
        AI + "4x crops at frame 120: B (the four off) is crisper: the hedgehog's eyes, mouth line and fur are drawn more clearly and the sign's letter edges are "
        "sharper; A (to_qkv alone) is as soft as the four on.",
        AI + "strip: the store sign backdrop is gone by frame 60 in B and by frame 121 in A, so the arms part early (21.9 dB at frame 24). Frame-difference images: "
        "the letters' outlines are brighter in B at frames 60, 120 and 180 and a leaf moves into the text window's lower right corner in B; in the leaves window B "
        "has two bright patches at frame 120 where parts of the backdrop change between frames (the temporal flower crop shows a flower fading over frames 124 to "
        "127), and A is steady there. The temporal sign crops are steady in both arms.",
    ],
    "m8-s42": [
        "RESULT (cells mystic8-on-s42, mystic8-off-s42): on ErosMax + Mystic 8 at seed 42 the four off do not show the gain by RULE.txt: detail is a GAIN (18% "
        "higher at frame 24, 15% at frame 120, and the crops show it), but the static regions are WORSE by the rule's own margin (text 81% higher, leaves 76% "
        "higher), so the pair fails the rule's 'no measure worse' half. Brightness small (B 0.2 and 0.7 grey levels closer). Cost from the job records: 2.290 s a "
        "forward against 1.808 (+3.86 s on the 8-forward clip). With seed 44 (task 1150's pair own-m8-ex4: no gain) neither seed supports the four off on this model.",
        AI + "4x crops at frame 120: B (the four off) draws the hedgehog more crisply (eye highlights, teeth, finer fur and spines); A is soft. The sign box holds "
        "different content in the two arms (in B the sign has moved), so the letters cannot be compared one to one; the letter edges that show look sharper in B.",
        AI + "strip: both start alike. In A the framing stays close to the start picture and the store sign backdrop turns into plant shelves by frame 121. In B "
        "the framing shifts already at frame 60 (the green side sign slides right, more flowers at the left) and by frame 121 the backdrop is another plant-shelf "
        "scene with the big sign cut off at the top: the picture as a whole moves more in B.",
        AI + "frame-difference images: text window, A has thin dim letter outlines that fade by frame 180; B has bright double outlines at frames 24 and 60 (the "
        "picture slides) and bright bars and a patch at 120 and 180. Leaves window: A is dim at 24, 60 and 180 with one bright patch at 120; B has bright leaf and "
        "shelf-line outlines at all four frames. The temporal sign and flower crops (frames 120 to 127) are steady in both arms (B's windows hold other content). So "
        "in these stills the higher static numbers of B come from the whole picture drifting and re-framing, not from frame-to-frame shimmer inside 8 frames.",
    ],
    "m8-qkv-s42": [
        "RESULT (the optional fifth clip): to_qkv at hifi2 alone shows no gain on ErosMax + Mystic 8 at seed 42 by RULE.txt, and the static regions are WORSE by "
        "the rule's own margin (text 34% higher, leaves 63% higher in B). Detail is 1% higher in B at frame 24 and 4% at frame 120 (mixed: 8% and 28% of the "
        "four-off detail gain); brightness small (B 0.4 grey levels further from the start picture at frame 24, 1.3 closer at frame 120). Cost from the job "
        "records: 1.827 s a forward against 1.808 (+0.15 s on the 8-forward clip). With seed 44 (pair m8-qkv-s44: nothing) to_qkv alone helps on neither seed of "
        "this model and is worse on one by the numbers. The arms are different pictures by mid-clip (15.6 dB at frame 120), so one seed's static numbers move a lot.",
        AI + "strip: the arms match at frames 0 and 60. A (the four on) keeps the big store sign in view to the end, with potted plants on shelves under it "
        "from frame 121. In B the backdrop at frame 121 is another plant-shelf scene with the big sign cut off at the top, and at frames 181 and 242 metal "
        "shelves with flowers and the sign almost gone: B's picture re-frames more than A's from frame 121.",
        AI + "4x crops at frame 120: the hedgehog is a touch crisper in B (teeth and eye highlights show, slightly finer fur), A is soft; the sign's letters are "
        "about equally soft and B's sign sits a little higher. A small difference, as the numbers say.",
        AI + "frame-difference images: text window, the letters' outlines are about as bright in both arms at frames 24 and 60; at 120 and 180 B's are brighter "
        "and larger, with vertical bars at 180 (the sign slides), and A's are dim at 120 and faint at 180. Leaves window: A is dim at 24, has moderate leaf and "
        "shelf-line outlines at 60, one large bright patch at 120 and dim lines at 180; B is a little brighter at 24 and has bright leaf and shelf-line outlines "
        "at 60, bright lines and patches across the window at 120 and moderate outlines at 180. The temporal sign and flower crops (frames 120 to 127) are steady "
        "in both arms; in A a pot and its label grow slowly over the 8 frames. So the images agree with the numbers that B changes more between frames from "
        "frame 60 on, and in these stills it is the whole picture drifting and re-framing, not frame-to-frame shimmer inside 8 frames.",
    ],
    "m8-qkv-off-s42": [
        "RESULT: for information (what the other three add on top of to_qkv, seed 42): a detail GAIN by RULE.txt (16% higher in B at frame 24, 10% at frame 120, "
        "and the crops show it); static regions small (text 35% higher in B, leaves 8% higher: worse on one window only, so not worse by the rule's margin); "
        "brightness small. Cost from the job records: 2.290 s a forward against 1.827 (+3.70 s on the 8-forward clip). This does not make the four off a gain on "
        "this model: against the four on (pair m8-s42) their static regions are 81% and 76% worse.",
        AI + "4x crops at frame 120: B (the four off) draws the hedgehog more crisply (eye highlights, teeth, finer fur) than A (to_qkv alone). The sign box "
        "holds different content in B (the sign has moved right, only 'HO' and 'H' show), so the letters cannot be compared one to one.",
        AI + "strip: both start alike. B's framing shifts already at frame 60 (the green side sign is larger and shifted); from frame 121 both arms show plant "
        "shelves in place of the store sign wall, with different content, and the big sign is cut off at the top in both.",
        AI + "frame-difference images: text window, A has moderate letter outlines at frames 24, 60 and 120 and dim ones at 180; B's are brighter at 24, bright "
        "double outlines at 60 (the sign slides), bars and parts of letters at 120 and a textured patch at 180 (other content moves into the window). Leaves "
        "window: A is dim at 24 and has bright leaf and shelf-line outlines at 60 and 120 and moderate ones at 180; B is brighter at 24, 60 and 180 and about the "
        "same at 120. Temporal sign crops (frames 120 to 127): A is steady; B's window holds the moved sign, a wall and a door frame and drifts slowly, no "
        "shimmer. Temporal flower crops: both show a shelf post, pots and a red flower, steady; B's post and label are a touch crisper. No frame-to-frame "
        "shimmer in either arm in these stills.",
    ],
    "v1t-qx-on": [
        "RESULT (cell v1t8-qkv-sdpa-s44): on ErosMax 8 at seed 44, to_qkv and ring attention (SDPA) off together do not show the gain by RULE.txt: detail +9% at "
        "frame 24 and +15% at frame 120 (small: the rule asks for 10% at both; 83% and 150% of the four-off detail gain), static text 9% lower but leaves 16% higher "
        "(small; 31% and -64% of the four-off static gain, under the two-thirds test), brightness B 8 grey levels darker at frame 120. Cost from the job records: "
        "2.178 s a forward against 1.808 on and 2.298 off: +0.37 s a forward (+2.96 s a clip), three quarters of the four off's extra cost (+0.49 s, +3.92 s) "
        "without its static-region gain. to_qkv alone (task 1150's split-oq, +0.02 s a forward) reached 92% and 90% of the static gain; adding SDPA to it did not "
        "keep that on this seed.",
        AI + "strip: A (the four on) keeps the store sign wall behind the characters through frames 0, 60, 121, 181 and 242. In B the backdrop turns into metal "
        "plant shelves with potted plants from frame 121 on and the sign wall is gone; the characters and the green side sign are the same. That is why B is 8 grey "
        "levels darker at frame 120: darker shelves in place of the light wall, other content, not a dimming of the same picture.",
        AI + "4x crops at frame 120: B's hedgehog is a little crisper (eyelashes, fur strands, a clearer mouth); A is soft. The sign's letters are slightly "
        "crisper in B and legible in both.",
        AI + "frame-difference images: text window, A is dim with a few bright spots at frame 120; B is dim with faint letter outlines at 120 and 180 (the sign "
        "shifts slightly), no bright patches. Leaves window: A is dim noise with a few bright spots at 120 and 180; B is dim with vertical streaks (shelf posts) and "
        "a bright patch at the top left at 120. Temporal sign crops (frames 120 to 127): steady in both. Temporal flower crops: A shows the start picture's flowers, "
        "steady; B shows shelf posts and pots (the changed backdrop), steady. These stills show no flicker in either arm.",
    ],
    "v1t-qx-off": [
        "RESULT: for information (what FF-up and the matmul mode add on top of to_qkv and SDPA, ErosMax 8, seed 44): static regions are a GAIN by the numbers (text "
        "21% lower, leaves 36% lower in the four off) and the frame-difference images agree; detail mixed (+2% / -4%), brightness small. Cost from the job records: "
        "2.298 s a forward against 2.178 (+0.96 s on the 8-forward clip). So on this seed the static-region gain of the four off is not reached with to_qkv and "
        "SDPA alone.",
        AI + "strip: A (to_qkv and SDPA off) turns the backdrop into plant shelves from frame 121; B (the four off) keeps the sign wall to the end, as the four on "
        "does. 4x crops at frame 120: the hedgehog is about equally crisp in both (B's teeth a little clearer); the sign's letters are alike.",
        AI + "frame-difference images: text window, A has faint letter outlines at frames 120 and 180; B is dim noise with one small bright spot at 120 and no "
        "outlines (B's sign is steadier). Leaves window: A has vertical streaks and a bright patch at the top left at frame 120; B is even dim noise at all four "
        "frames. Temporal flower crops (frames 120 to 127): A shows shelf posts and pots, B the start picture's flowers, both steady. Temporal sign crops: steady "
        "in both, equally legible. These stills show no flicker in either arm.",
    ],
}
assert not set(mine) & set(reads), sorted(set(mine) & set(reads))
reads.update(mine)
sections = {
    # head: lines; a head of task #1150's sections replaces that section
}
notes = []
for name, body in (("reads1168.json", reads), ("sections1168.json", {"page_notes": notes, "sections": sections})):
    (HERE / (name + ".tmp")).write_text(json.dumps(body, indent=1) + "\n")
    (HERE / (name + ".tmp")).replace(HERE / name)
print(f"wrote reads1168.json ({len(reads)} pairs, {len(mine)} of task 1168) and sections1168.json ({len(sections)} sections)")
