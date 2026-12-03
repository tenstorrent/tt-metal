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
