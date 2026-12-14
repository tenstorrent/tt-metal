# t1831: put the dated section and the fix-line update into the private table (run once; refuses a second run).
# Use: python apply1831.py SECTION-cells-base.md FIX-update.txt /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md
import subprocess
import sys
from pathlib import Path

sec = Path(sys.argv[1]).read_text()
fix = " ".join(Path(sys.argv[2]).read_text().split())
tab = Path(sys.argv[3])
now = subprocess.run(["date", "+%Y-%m-%d %H:%M"], env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"},
                     capture_output=True, text=True).stdout.strip()
sec, fix = sec.replace("@@NOW@@", now), fix.replace("@@NOW@@", now)
assert "@@" not in sec + fix
assert "luma lines are read on raw clips; the serving host corrects them for users" in sec
lines = tab.read_text().split("\n")
assert "(task #1831)" not in "\n".join(lines), "already applied"
i = 13
assert lines[i].startswith("Fix for LightX2V + pictures or video + start + last:"), lines[i][:80]
lines[i] += " " + fix
text = "\n".join(lines).rstrip("\n") + "\n" + sec.rstrip("\n") + "\n"
tab.write_text(text)
print("applied at", now, "PST; lines", text.count("\n"))
