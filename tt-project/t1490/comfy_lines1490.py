#!/usr/bin/env python3
"""comfy_lines1490.py COMFY_DIR FILE A B: print lines A..B of a file of the staged ComfyUI as text (python3 -I -B,
run from outside COMFY_DIR; nothing is imported or run)."""
import pathlib, sys

lines = (pathlib.Path(sys.argv[1]) / sys.argv[2]).read_text().splitlines()
for n in range(int(sys.argv[3]), min(int(sys.argv[4]), len(lines)) + 1):
    print(f"{n}: {lines[n - 1][:230]}")
