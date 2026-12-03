#!/usr/bin/env python3
"""Task #1191: writes reads1191.json (the by-eye lines under each pair: those of tasks #1150 and #1168, unchanged, plus
this task's) and sections1191.json (this task's page notes and text sections). The reads are an AI's reads of the
stills named on the page; nobody watched motion. Rerun, then mkpairs1191.py, then `page1191.sh table`."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AI = "AI read of the stills (nobody watched motion): "

reads = json.loads((HERE.parent / "t1168" / "reads1168.json").read_text())
mine = {
    "v1t-qkv-s42": [
        "RESULT (cell v1t8-qkv-s42): NO GAIN by RULE-SEED42.txt: to_qkv at hifi2 alone does not hold its static-region gain on ErosMax 8 at seed 42. "
        "Static regions: text 2.550 against 2.687 grey levels a frame (5% lower in B), leaves 0.736 against 0.801 (8% lower); at seed 44 they were 26% "
        "and 23% lower (0.369 against 0.498, 0.275 against 0.358). Detail 2% and 1% higher at frames 24 and 120, brightness no difference: no harm. "
        "B reaches 19% and 35% of the four off's static gain at this seed (92% and 90% at seed 44). Cost from the job records: 1.825 s a forward against "
        "1.806 (+0.15 s on the 8-forward clip). The two seeds do not agree.",
        AI + "4x crops at frame 120: the hedgehog and the sign's letters are equally soft in both arms; B (to_qkv alone) shows no more detail than A (the four on).",
        AI + "strip: the same scene and motion in both arms. The camera slowly pushes in: the green side sign and the price sign slide right and are partly "
        "out of frame from frame 181. At seed 44 the camera stood still (strip of pair split-oq), so there the two windows were static; here they hold camera "
        "motion (static text 2.687 in the four-on arm against 0.498 at seed 44), and the static measure mixes that motion with shimmer.",
        AI + "frame-difference images: text window, the letters' outlines are lit in both arms at frames 24, 60, 120 and 180 (moving edges: the push-in), "
        "about equally bright; A has a few brighter patches at frame 120, no clear difference. Leaves window: dim in both and about equal; the hedgehog's "
        "spines enter at frame 180 in both. Temporal sign and flower crops (frames 120 to 127): steady in both. No frame-to-frame shimmer in either arm in "
        "these stills, and no visible gain or harm from to_qkv alone: the crops agree with the numbers.",
    ],
    "v1t-s42": [
        "RESULT (cell v1t8-off-s42, against cell v1t8-on-s42): for information, the tree default of this file: the four off against the four on at seed 42 "
        "is a GAIN by RULE.txt's margins on static regions (text 1.949 against 2.687, 28% lower in B; leaves 0.615 against 0.801, 23% lower) and on detail "
        "(15% higher at frame 24, 13% at frame 120; the crops show it on the hedgehog); brightness no difference. Seed 44 read the same way (28% and 26% "
        "lower, detail 11% and 10% higher). Cost from the job records: 2.287 s a forward against 1.806 (+3.85 s on the 8-forward clip; +0.490 s a forward "
        "at seed 44). Caveat: B pushes in a little less than A and the two clips are different pictures by the end (PSNR 14.4 dB at frame 240), so part of "
        "B's lower static numbers may be less camera motion in the windows, not less shimmer. A default change is a proposal only.",
        AI + "4x crops at frame 120: B (the four off) draws the hedgehog a little more crisply (the spines at the top, the eyes, the mouth line); the sign's "
        "letters are about alike, B's edges a touch sharper.",
        AI + "strip: the same scene and motion; both arms push in, B a little less: at frames 181 to 242 B still shows more of the green side sign and of "
        "the price sign than A.",
        AI + "frame-difference images: text window, about equal at frames 24 and 60; at frame 120 A has bright blotches around the letters where B has only "
        "thin, dimmer outlines; at 180 B is dimmer than A. Leaves window: B a touch brighter at the top left at frame 24, equal at 60 and 120, B almost "
        "black at 180; the hedgehog's spines show at the right edge at 180 in both, brighter in A. Temporal sign and flower crops (frames 120 to 127): "
        "steady in both; B's framing is shifted a few pixels (less push-in). No frame-to-frame shimmer in either arm in these stills.",
    ],
    "v1t-qkv-off-s42": [
        "RESULT: for information (what the other three add on top of to_qkv, seed 42): a detail GAIN by RULE.txt's margins (13% higher in B at frame 24, "
        "12% at frame 120, and the crops show it on the hedgehog); static regions small (text 1.949 against 2.550, 24% lower in B; leaves 0.615 against "
        "0.736, 16% lower); brightness small. Cost from the job records: 2.287 s a forward against 1.825 (+3.69 s on the 8-forward clip). At this seed "
        "most of the four off's difference from the four on comes with the other three switches (AGMM accurate, ff_up and SDPA at hifi2), not with to_qkv. "
        "The same caveat as pair v1t-s42: B pushes in a little less than A.",
        AI + "4x crops at frame 120: B (the four off) draws the hedgehog a little more crisply than A (to_qkv alone); the sign's letters are alike.",
        AI + "strip: A pushes in as the four on does, B a little less (more of the two signs stays in frame at frames 181 to 242).",
        AI + "frame-difference images: text window, equal at frames 24 and 60; at 120 A's letter strokes are brighter (most on 'HOME'), B's dimmer; at 180 "
        "A is brighter than B. Leaves window: about equal at 24, 60 and 120 (B a touch brighter at the top left at 24), B dimmer at 180. Temporal sign and "
        "flower crops (frames 120 to 127): steady in both. No frame-to-frame shimmer in either arm in these stills.",
    ],
}
assert not set(mine) & set(reads), sorted(set(mine) & set(reads))
reads.update(mine)
sections = {
    # head: lines; a head of an earlier task's sections replaces that section
    "Second seed (task 1191): the answer, the camera caveat and what was not checked": [
        "to_qkv at hifi2 alone does not hold its static-region gain on ErosMax 8 at seed 42: NO GAIN by RULE-SEED42.txt (static text and leaves 5% and 8% "
        "lower than the four on, against 26% and 23% lower at seed 44); no harm (detail +2% and +1%, brightness no difference); the crops show the same "
        "picture quality in both arms. The two seeds do not agree. No further seed, switch or model was started.",
        "The four off against the four on (the tree default of this file) reads a GAIN at both seeds: static 28% and 23% lower at seed 42 (28% and 26% at "
        "seed 44), detail 15% and 13% higher (11% and 10%), for +0.48 s a forward (+0.49). A default change is a proposal only.",
        "Camera caveat: at seed 44 the camera stands still, so the text and leaves windows are static; at seed 42 the camera pushes in, the signs slide "
        "through the windows, and the four-on arm reads 2.687 and 0.801 grey levels a frame against 0.498 and 0.358 at seed 44. At seed 42 the measure "
        "mixes camera motion with shimmer, and the four off pushes in a little less than the other two arms, so part of its lower numbers may be less "
        "motion. Seed 42 is therefore a weaker test of static-region shimmer than seed 44; it does show that to_qkv alone changes neither the numbers nor "
        "the look there.",
        "Not checked: nobody watched motion (an AI read stills and crops only); no VBench (numbers and crops agree on the deciding pair); one case (the "
        "hedgehog start frame), two seeds, 8 forwards only; whether the static measure is valid under camera motion; a seed with a still camera beyond "
        "seed 44; no timing run (the costs are single first clips' job records).",
        "Jobs (blx04 through the broker, served tree 9cf21b09f31b, the same start noise, full attention, no low-res stage), each arm by its job log's "
        "load_switches= line: 344 the four on (H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0), ended 21:32 PST 12-02; 353 to_qkv alone (MINIMAX_H3_AGMM_MODE="
        "balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=lofi), ended 22:02 PST; 358 the four off "
        "(MINIMAX_H3_AGMM_MODE=accurate, the other three hifi2), ended 23:02 PST.",
    ],
    "Second seed (task 1191): cost from the job records (no timing run)": [
        "A forward (median of the clip's 8 step times): the four on 1.806 s (job 344), to_qkv alone 1.825 s (job 353), the four off 2.287 s (job 358). "
        "to_qkv alone costs +0.019 s a forward (+0.15 s on 8 forwards; task 1150 read +0.021 at seed 44); the four off cost +0.481 s a forward (+3.85 s on "
        "8 forwards; task 1150 read +0.490). The two seeds' costs agree.",
        "Reconcile, job 344 (the four on): 8 x 1.8065 = 14.452 + first forward over the median 3.447 = 17.899 (the 8 steps) + 0.043 denoise outside the "
        "steps + encoder 6.715 + start-frame encode 2.553 + audio 6.973 + VAE decode 4.513 = 38.696; whole clip 38.799; residue 0.103 s outside the section timers.",
        "Reconcile, job 353 (to_qkv alone): 8 x 1.8255 = 14.604 + first forward over the median 2.603 = 17.207 + 0.041 + encoder 5.816 + start-frame "
        "encode 2.209 + audio 5.746 + VAE decode 2.459 = 33.478; whole clip 33.573; residue 0.095 s.",
        "Reconcile, job 358 (the four off): 8 x 2.287 = 18.296 + first forward over the median 3.919 - 0.042 (forwards 2 to 8 run under the median) = "
        "22.173 + 0.043 + encoder 6.662 + start-frame encode 2.650 + audio 6.669 + VAE decode 4.962 = 43.159; whole clip 43.263; residue 0.104 s.",
        "The whole-clip seconds are not comparable between the arms: each is the first clip of its process on a loaded host (load 44 to 56), and the "
        "differences sit in host-side parts, not in the switches: the decode's joining of chunks took 2.04, 0.28 and 2.56 s (device part 1.92, 1.72 and "
        "1.95 s), the encoder 6.7, 5.8 and 6.7 s, the audio 7.0, 5.7 and 6.7 s, the first forward's set-up 3.4, 2.6 and 3.9 s. Only the forward medians "
        "are the cost of a switch.",
    ],
}
notes = []
for name, body in (("reads1191.json", reads), ("sections1191.json", {"page_notes": notes, "sections": sections})):
    (HERE / (name + ".tmp")).write_text(json.dumps(body, indent=1) + "\n")
    (HERE / (name + ".tmp")).replace(HERE / name)
print(f"wrote reads1191.json ({len(reads)} pairs, {len(mine)} of task 1191) and sections1191.json ({len(sections)} sections)")
