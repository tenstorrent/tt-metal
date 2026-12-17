#!/usr/bin/env python3
"""msg1971.py FILL.json: MESSAGE-draft.md of task 1971 with its {{PLACEHOLDERS}} filled from FILL.json (key -> text),
printed to stdout; exits 1 if a placeholder is left or a key is unused."""
import json, re, sys, os

here = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(here, "MESSAGE-draft.md")).read()
fill = json.load(open(sys.argv[1]))
for k, v in fill.items():
    if "{{%s}}" % k not in s:
        sys.exit(f"msg1971: key {k} is not in the draft")
    s = s.replace("{{%s}}" % k, v)
left = re.findall(r"\{\{[A-Z0-9_]+\}\}", s)
if left:
    sys.exit(f"msg1971: left unfilled: {left}")
sys.stdout.write(s)
