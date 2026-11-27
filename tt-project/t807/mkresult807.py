#!/usr/bin/env python3
"""Build a run's result.json from report.md (t807).

usage: mkresult807.py <fill.json> <fields.json> <out result.json>
fill.json: {"ANSWER": "...", "vb8.d1": "...", ...} for the {{name}} marks in report.md.
fields.json: the other result.json fields (status, summary, artifacts, ...). The filled report becomes `message`.
Refuses to write while a {{mark}} is left or a fill key is unused.
"""
import json
import pathlib
import re
import sys

here = pathlib.Path(__file__).resolve().parent
fill = json.loads(pathlib.Path(sys.argv[1]).read_text())
fields = json.loads(pathlib.Path(sys.argv[2]).read_text())
text = (here / "report.md").read_text()
unused = [k for k in fill if "{{" + k + "}}" not in text]
for k, v in fill.items():
    text = text.replace("{{" + k + "}}", v)
left = sorted(set(re.findall(r"\{\{[^}]+\}\}", text)))
if left or unused:
    sys.exit(f"mkresult807: marks left {left}, fill keys unused {unused}")
fields["message"] = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
pathlib.Path(sys.argv[3]).write_text(json.dumps(fields, indent=1) + "\n")
print(f"mkresult807: wrote {sys.argv[3]} ({len(fields['message'])} characters in message)")
