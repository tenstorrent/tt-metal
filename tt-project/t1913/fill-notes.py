#!/usr/bin/env python3
"""t1913: fills the two note drafts for the landing. Usage: fill-notes.py <landed sha> <clip: queued|ran|failed> [clip line]
Writes note-serving.out.txt and note-ltx-rt-mac-landed.out.txt beside the drafts and prints their sizes."""
import pathlib, sys
here = pathlib.Path(__file__).parent
sha, clip = sys.argv[1], sys.argv[2]
extra = sys.argv[3] if len(sys.argv) > 3 else ""
jobs = "broker jobs 330 and 332 (two jobs of at most 570 s: the first paid the cold kernel cache)"
clip_serving = {
    "queued": "The LightX2V 10 s clip with a voice and first + last pictures on this head has not run yet: it is queued as broker job 335, and I send its row when it ends.",
    "ran": "The LightX2V 10 s clip with a voice and first + last pictures ran on this head as broker job 335, rc 0. " + extra,
    "failed": "The LightX2V 10 s clip with a voice and first + last pictures did not finish on this head (broker job 335). " + extra,
}[clip]
clip_mac = {
    "queued": "A LightX2V 10 s clip with a voice and first + last pictures on this head is queued as broker job 335; it is outside your contract and we claim nothing from it.",
    "ran": "A LightX2V 10 s clip with a voice and first + last pictures also ran on this head (broker job 335, rc 0); it is outside your contract and we claim nothing from it.",
    "failed": "A LightX2V 10 s clip with a voice and first + last pictures did not finish on this head (broker job 335). " + extra,
}[clip]
s = (here / "note-serving.txt").read_text().replace("@SHA@", sha)
s = s.replace("@JOBS@", "It took " + jobs + "; all 45 compare lines read the same as job 317's and the devices closed cleanly both times. " + clip_serving)
m = (here / "note-ltx-rt-mac-landed.txt").read_text().replace("@SHA@", sha).replace("@JOBS@", jobs).replace("@CLIP@", clip_mac)
for name, text in (("note-serving.out.txt", s), ("note-ltx-rt-mac-landed.out.txt", m)):
    assert "@" not in text.replace("[Authored by AI]", ""), name
    assert text.rstrip().endswith("[Authored by AI]") and len(text) < 4000, name
    (here / name).write_text(text)
    print(name, len(text))
