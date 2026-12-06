#!/usr/bin/env python3
"""pf1405.py START_PICTURE CLIP...: /home/smarton/chat-run/perframe.py as it is, with its frame list taken from env FR (comma list)
and its flicker printed to 4 decimals. The source is read and run here; the chat's file is not changed."""
import os
import sys

SRC = "/home/smarton/chat-run/perframe.py"
src = open(SRC).read()
a = "FR = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120]"
b = '"flicker %.2f"'
assert src.count(a) == 1 and src.count(b) == 1, "perframe.py changed"
src = src.replace(a, "FR = [int(v) for v in os.environ['FR'].split(',')]").replace(b, '"flicker %.4f"')
if "import os" not in src:
    src = "import os\n" + src
exec(compile(src, SRC, "exec"))
