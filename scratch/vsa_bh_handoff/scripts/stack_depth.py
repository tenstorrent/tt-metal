"""Worst-case static stack depth of a RISC-V kernel ELF: frames from `addi sp,sp,-N`, edges from direct calls."""
import re
import subprocess
import sys

import os

OD = os.path.join(os.environ.get("TT_METAL_HOME", os.getcwd()), "runtime/sfpi/compiler/bin/riscv-tt-elf-objdump")


def analyze(elf):
    out = subprocess.run([OD, "-d", elf], capture_output=True, text=True).stdout
    funcs, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
        if m:
            if m.group(1).startswith(".L"):
                continue
            cur = m.group(1)
            funcs[cur] = {"frame": 0, "calls": set()}
            continue
        if cur is None:
            continue
        m = re.search(r"addi\s+sp,sp,-(\d+)", line)
        if m:
            funcs[cur]["frame"] += int(m.group(1))
        m = re.search(r"\b(?:jal|call|j|tail)\s+(?:ra,)?[0-9a-f]+ <([^>+]+)(?:\+0x[0-9a-f]+)?>", line)
        if m and m.group(1) != cur and not m.group(1).startswith(".L"):
            funcs[cur]["calls"].add(m.group(1))
    memo = {}

    def depth(f, stack):
        if f in memo:
            return memo[f]
        if f not in funcs or f in stack:
            return (0, [])
        best = (0, [])
        for c in funcs[f]["calls"]:
            d = depth(c, stack | {f})
            if d[0] > best[0]:
                best = d
        r = (funcs[f]["frame"] + best[0], [(f, funcs[f]["frame"])] + best[1])
        memo[f] = r
        return r

    roots = [f for f in funcs if "kernel_main" in f or f in ("_ZL11kernel_mainv",)] or ["_start"]
    return max((depth(r, frozenset()) for r in roots), key=lambda x: x[0])


for elf in sys.argv[1:]:
    d, chain = analyze(elf)
    print(f"{d:5d} B  " + " > ".join(f"{f[:28]}({n})" for f, n in chain))
