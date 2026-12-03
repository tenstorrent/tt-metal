#!/usr/bin/env python3
"""fold1244.py: put task #1244's section into the chained-stream report and its lines into STATE.txt, each written
beside the file and renamed over it. It edits nothing else there; RULE.txt and RULE-TONE.txt are not touched.
The files as they stood are kept first as REPORT-1226-0725.md and STATE-1226-0725.txt (made by hand, cp -n).
usage: python3 fold1244.py   (run once; it refuses a second fold)"""
import os, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = Path("/home/smarton/fasth3/private/lx-chain-runaway")


def put(path, text):
    tmp = path.with_name(path.name + ".t1244.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def once(text, anchor):
    assert text.count(anchor) == 1, (anchor, text.count(anchor))
    return text.index(anchor)


rep = (R / "REPORT.md").read_text()
assert "task #1244" not in rep and (R / "REPORT-1226-0725.md").read_text() == rep
section = (HERE / "SECTION-1244.md").read_text().rstrip("\n") + "\n\n"
head_anchor = "the second picture (earlier: REPORT-1226-0527.md, REPORT-1226-0728.md).\n"
i = once(rep, head_anchor) + len(head_anchor)
head = ("Section N2 (a tone match that survives a change of scene: a capped match, a reference that follows the scene) is task #1244's, added\n"
        "08:52 PST 12-03: checked on the CPU on kept frames only, no candidate passed the go check, so no clip was rendered (the report as it stood\n"
        "before: REPORT-1226-0725.md).\n")
rep = rep[:i] + head + rep[i:]
j = once(rep, "\n## T (table;") + 1
put(R / "REPORT.md", rep[:j] + section + rep[j:])

st = (R / "STATE.txt").read_text()
assert "task #1244" not in st and (R / "STATE-1226-0725.txt").read_text() == st
a = "its arm E at 07:28 PST).\n"
i = once(st, a) + len(a) - 3
st = st[:i] + "; task #1244's block added 08:52 PST" + st[i:]
a = "Earlier: STATE-1220-0317.txt, STATE-1226-0527.txt, STATE-1226-0728.txt."
i = once(st, a) + len(a) - 1
st = st[:i] + ", STATE-1226-0725.txt" + st[i:]
a = "No proposal to switch it on went to sulphur.\n"
i = once(st, a) + len(a)
st = st[:i] + (HERE / "STATE-1244.txt").read_text().rstrip("\n") + "\n" + st[i:]
old = ("  not run by anyone: level 1.0 on blx04; the pick at another target than 0.85; a reference that follows a change of scene, or a limit on how far the match may move a\n"
       "    picture; the pick inside serving or a stream client.\n")
i = once(st, old)
new = ("  not run by anyone: level 1.0 on blx04; the pick at another target than 0.85; the pick inside serving or a stream client.\n"
       "  computed on kept frames only, never rendered (task #1244): a limit on how far the match may move a picture; a reference that follows a\n"
       "    change of scene.\n")
st = st[:i] + new + st[i + len(old):]
put(R / "STATE.txt", st)

(R / "t1244").mkdir(exist_ok=True)
for name in ("RULE-1244.txt", "cpu1244.txt", "rows-1244.txt", "after1244.txt", "sweep1244.txt"):
    shutil.copyfile(HERE / name, R / "t1244" / name)
print("folded:", R / "REPORT.md", (R / "REPORT.md").stat().st_size, "bytes;", R / "STATE.txt", (R / "STATE.txt").stat().st_size, "bytes;", sorted(p.name for p in (R / "t1244").iterdir()))
