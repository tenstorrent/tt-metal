# t1818: put the dated section and the fix-line update into the private table (run once; refuses a second run).
# Use: python apply_section.py SECTION-cells-base.md /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md
import subprocess
import sys
from pathlib import Path

sec = Path(sys.argv[1]).read_text()
tab = Path(sys.argv[2])
now = subprocess.run(["date", "+%H:%M"], env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"},
                     capture_output=True, text=True).stdout.strip()
for old, new in (
    ("seed 43 falls from 125 to 89-99 by frame 40 and stays;", "seed 43 falls from 125 to 94 by frame 40 and stays at 89-99;"),
    ("at 87-101 from frame 32 to 176,", "at 87-101 from frame 32 to 184,"),
    ("job logs `/home/smarton/fasth3/data/ref-cells-base/out/carry-lx/run-*.log`;",
     "job logs `/home/smarton/fasth3/data/ref-cells-base/jobs/t1818-*.log`;"),
):
    assert old in sec, old
    sec = sec.replace(old, new)
sec = sec.replace("@@NOW@@", now)
sec = sec.replace("@@CLIPS@@", " and, only if the box's CPU lock gave that step its turn before 20:28 PST 12-13,"
                  " `cells-base/carry-lx-s<seed>.mp4` (the three raw clips side by side)")
assert "@@" not in sec
lines = tab.read_text().split("\n")
assert "(task #1818)" not in "\n".join(lines), "already applied"
i = 13
assert lines[i].startswith("Fix for LightX2V + pictures or video + start + last:"), lines[i][:80]
assert lines[i].endswith("are in the section added at the end (task #1810)."), lines[i][-80:]
lines[i] += (f" Update 2026-12-13 {now} PST (task #1818): the two candidates that need no code were run on the same sheet,"
             " picture (128.5) and start noise. The ref2v 8-step file at 8 forwards keeps the picture's level on 3 of 3 seeds"
             " (middles 120.3 / 119.8 / 122.3 against 67.5 / 83.2 / 78.7 for the 4-step file as served), holds the cat 3 of 3"
             " and is not soft, by the rule written before the clips; but its clips show doubled objects (sign, price tag,"
             " product box) on 3 of 3 seeds and panels of the reference sheet pasted into the frame on seed 44, so it is a"
             " candidate, not a fix that can be served as run. The 4-step file at strength 0.7 keeps the level on 1 of 3"
             " (118.8 / 94.2 / 94.6) and is clean in look. Still no fix that can be served is known. What serving the 8-step"
             " file would take, and the next job on its artifacts (video shift 6 / 3, the v1.1 8-step file, the sparse"
             " preset), are in the section added at the end (task #1818).")
text = "\n".join(lines).rstrip("\n") + "\n" + sec
tab.write_text(text)
print("applied at", now, "PST; lines", text.count("\n"))
