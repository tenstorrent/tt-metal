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
