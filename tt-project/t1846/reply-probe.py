#!/usr/bin/env python3
"""Task 1846 wait probe: has ltx-rt-mac answered note fac4a70064f0fb7c (the ring arithmetic/backend that stays)?

Read-only. Exit 0 once a note from ltx-rt-mac to FastH3 filed after the question replies to it or names it,
task 1846 or the tile-row split; exit 1 with one fixed line until then.
"""
import json
import sys

INBOX = "/home/smarton/.tt-project/upstream.jsonl"
ASKED = "fac4a70064f0fb7c"
SENT_AT = 1797288872  # epoch of the question, host clock
WORDS = (ASKED, "1846", "tile-row", "tile row")


def main():
    try:
        lines = open(INBOX, errors="replace").read().splitlines()
    except OSError:
        print("t1846: waiting for ltx-rt-mac's word on the ring arithmetic (note %s)" % ASKED)
        return 1
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("project") != "ltx-rt-mac" or row.get("to") != "FastH3":
            continue
        try:
            if float(row.get("ts") or 0) <= SENT_AT:
                continue
        except (TypeError, ValueError):
            continue
        text = "%s %s" % (row.get("title") or "", row.get("spec") or "")
        if row.get("reply_to") == ASKED or any(w in text for w in WORDS):
            print("t1846: ltx-rt-mac answered (note %s)" % row.get("fp"))
            return 0
    print("t1846: waiting for ltx-rt-mac's word on the ring arithmetic (note %s)" % ASKED)
    return 1


if __name__ == "__main__":
    sys.exit(main())
