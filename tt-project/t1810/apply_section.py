# t1810: put the dated section and the fix-line update into the private table (run once; refuses a second run).
import subprocess
import sys
from pathlib import Path

sec = Path(sys.argv[1]).read_text()
tab = Path(sys.argv[2])
now = subprocess.run(["date", "+%H:%M"], env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"},
                     capture_output=True, text=True).stdout.strip()
old = ("With the bright\n  picture the clip then falls for 32 to 48 frames and stays flat; with the dimmed picture there is no fall.")
new = ("With the bright\n  picture the clip then falls over the first 30 to 50 frames and stays flat; with the dimmed picture there is no\n  fall.")
assert old in sec
sec = sec.replace(old, new)
old7 = ("7. Matching the level on the host after the render (the serving host's correction named in the head line): moves the\n"
        "   level of the frames, not read here; it would not undo the change of scene seen from frame 60.")
new7 = ("7. Matching the level on the host after the render (the serving host's correction named in the head line): not read\n"
        "   here (raw clips only). The two arms show the same scene and motion, so what differs between them is the level;\n"
        "   whether a level match on the host gives back the picture's look (contrast, colour) was not read.")
assert old7 in sec
sec = sec.replace(old7, new7)
sec = sec.replace("@@NOW@@", now)
sec = sec.replace("@@CLIPS@@", " and `cells-base/twolevel-lx-s<seed>.mp4` (the two raw clips side by side, (a) left, (b) right)")
assert "@@" not in sec
lines = tab.read_text().split("\n")
assert "(task #1810)" not in "\n".join(lines), "already applied"
i = 13
assert lines[i].endswith("Rows in the section added at the end (task #1804)."), lines[i][-80:]
lines[i] += (f" Update 2026-12-13 {now} PST (task #1810): with the same sheet and the start picture anchored at two levels"
             " (128.5 as it is, 88.0 dimmed), the clip goes to about the same level in both arms (middles 67.6 / 83.2 / 78.7"
             " against 76.8 / 80.1 / 79.6: own level on 3 of 3 seeds by the rule written before the clips, fixed distance on 0"
             " of 3). The dimmed picture's clip does not go dark (8 to 11 under its picture) and the cat is held 3 of 3 in each"
             " arm. So the recipe sets the level, and an anchored picture is not carried past the frames next to it. Still no"
             " fix is known. Candidates, each with its source, and the one job that would test two of them (LightX2V's ref2v"
             " 8-step adapter at 8 forwards; the 4-step adapter at strength 0.7) are in the section added at the end (task #1810).")
text = "\n".join(lines).rstrip("\n") + "\n" + sec
tab.write_text(text)
print("applied at", now, "PST; lines", text.count("\n"))
