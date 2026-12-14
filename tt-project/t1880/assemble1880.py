#!/usr/bin/env python3
"""Task 1880: put section c (head + rows table + tail) into the compare file, before its sources section.

usage: assemble1880.py <compare file> <stamp, e.g. "04:25 PST">
"""
import sys

HERE = __file__.rsplit("/", 1)[0]
FILL = {"@@AGREE@@": "99.94", "@@FREE@@": "483,224", "@@NBLK@@": "106", "@@NVID@@": "97", "@@DIFF@@": "286",
        "@@RFORCE@@": "16.9", "@@RLAST@@": "15.3"}
MARK = "## Sources and model card"
HEAD = "## c. The route comparison on CPU"


def main():
    path, stamp = sys.argv[1], sys.argv[2]
    rows = open(f"{HERE}/rows1880.md").read().split("\n\n")
    table = "\n\n".join(rows[:2])  # the sample line and the table; the call counts are in the tail's table
    head = open(f"{HERE}/section1880-head.md").read()
    for k, v in FILL.items():
        assert k in head, k
        head = head.replace(k, v)
    head = head.replace("@@TABLE@@", table)
    assert "@@" not in head
    section = head.rstrip("\n") + "\n\n" + open(f"{HERE}/section1880-tail.md").read().rstrip("\n") + "\n\n"
    doc = open(path).read()
    assert doc.count(MARK) == 1
    if HEAD in doc:  # a rerun replaces the section
        doc = doc[: doc.index(HEAD)] + doc[doc.index(MARK):]
    pointer = f"Added {stamp} 12-14 (task 1880): section c, the CPU comparison of the two routes on the saved Q and K.\n\n"
    where = "## Where things are"
    assert doc.count(where) == 1
    if "(task 1880): section c" not in doc:
        doc = doc.replace(where, pointer + where)
    doc = doc.replace(MARK, section + MARK)
    extra = "- No paper: NVIDIA's folder READMEs (searched for arxiv and paper), the model card and the authors' repo (both read again 12-14 04:17 PST) name none, and neither of the last two names sparse attention; section c cites code lines of both sides instead.\n"
    if "- No paper:" not in doc:
        doc = doc.rstrip("\n") + "\n" + extra
    open(path + ".tmp1880", "w").write(doc)
    import os
    os.replace(path + ".tmp1880", path)
    print(len(doc.splitlines()), "lines")


if __name__ == "__main__":
    main()
