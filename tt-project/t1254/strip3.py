#!/usr/bin/env python3
"""Task 1254: the difference strip of the device's 8-bit join against the authors' float join (L.join, L.cpu).

    fasth3-cpu <venv-ref>/bin/python -I -B tt-project/t1254/strip3.py
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("read1254", os.path.join(HERE, "read1254.py"))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

folder = os.path.join(r.OUT, "L")
a, b = r.yuv_clip(os.path.join(folder, "join.yuv")), r.yuv_clip(os.path.join(folder, "cpu.yuv"))
r.diff_strip(a, b, r.BIG, "L.join-L.cpu", ("L.join", "L.cpu"))
print("strip written:", [f for f in sorted(os.listdir(r.PRIV)) if "L.join-L.cpu" in f])
