#!/usr/bin/env python3
"""Task 1325: the chat's perframe.py, unchanged but for its list of printed frames, so that the last frame of a 4 s clip
(106) is printed too. Run as `python -I pf106.py PICTURE CLIP...`. The tool is read, never written; every figure is computed
by its own lines (margin, still set, luma mapping), only FR differs."""
import sys

TOOL = "/home/smarton/chat-run/perframe.py"
src = open(TOOL).read()
old = "FR = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120]"
assert src.count(old) == 1, "the tool's frame list changed: read it again"
exec(compile(src.replace(old, "FR = [8, 24, 106]"), TOOL + " with FR = [8, 24, 106]", "exec"))
