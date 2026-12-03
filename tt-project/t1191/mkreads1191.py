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
    # filled in by the run that reads the crops of each pair (pair name: lines)
}
assert not set(mine) & set(reads), sorted(set(mine) & set(reads))
reads.update(mine)
sections = {
    # head: lines; a head of an earlier task's sections replaces that section
}
notes = []
for name, body in (("reads1191.json", reads), ("sections1191.json", {"page_notes": notes, "sections": sections})):
    (HERE / (name + ".tmp")).write_text(json.dumps(body, indent=1) + "\n")
    (HERE / (name + ".tmp")).replace(HERE / name)
print(f"wrote reads1191.json ({len(reads)} pairs, {len(mine)} of task 1191) and sections1191.json ({len(sections)} sections)")
