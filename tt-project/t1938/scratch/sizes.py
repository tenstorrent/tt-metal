#!/usr/bin/env python3
"""Printed bytes of the dated 12-12/12-13 sections in the old Restrictions block (argument: restrictions.orig.md)."""
import sys
b = open(sys.argv[1], "rb").read()
lines = b.split(b"\n")
first = next(i for i, l in enumerate(lines) if b"while audio-ref work is open, up to 6 workers" in l)
last = max(i for i, l in enumerate(lines) if l.startswith(b"Until: the rows of the Flash reference job are delivered"))
tail = b"\n".join(lines[first:last + 1]) + b"\n"
print("block", len(b), "lines", len(lines), "tail lines", first + 1, "-", last + 1, "of", len(lines), "tail bytes", len(tail), "left", len(b) - len(tail))
