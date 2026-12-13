#!/usr/bin/env python3
"""state1745.py table1745.json: prints task 1745's state line for TABLE.md from the table's own readings (python -I)."""
import json, subprocess, sys

j = json.load(open(sys.argv[1]))
rs = j["rows"]
t = subprocess.run(["date", "+%H:%M"], env={"TZ": "America/Los_Angeles", "PATH": "/usr/bin:/bin"}, capture_output=True, text=True).stdout.strip()
ps = [str(r["n"]) for r in rs if r["bar"].startswith("passes")]
lo = [f"{r['n']} (open: {', '.join(r['open_lines'])})" for r in rs if r["bar"].startswith("level or better")]
no = [f"{r['n']} ({', '.join(k for k, v in r['lines'].items() if v == 'worse')})" for r in rs if r["bar"].startswith("does not pass")]
cm = sorted({f for k, v in j["console"]["misses"].items() if isinstance(v, list) for f in v})
print(f"State at {t} PST 12-13 (task #1745): **TT Console's LightX2V is scored with this table's own rule lines, and every row has two Console "
      f"columns: {len(ps)} of 14 rows {'is' if len(ps) == 1 else 'are'} level with or better than Console on every line"
      + (f" (row{'s' if len(ps) > 1 else ''} {', '.join(ps)})" if ps else "") + f"; {len(lo)} more on the lines that read: {'; '.join(lo) or 'none'}.** "
      f"Worse than Console on a line, by row: {'; '.join(no) or 'none'}. Lines Console itself misses by RULE.txt's fixed thresholds (lines to re-set, "
      f"none re-set here): {', '.join(cm) or 'none'}. The sub-section 'Against TT Console LightX2V' below has the columns, the figures and the pairs; no person watched.")
