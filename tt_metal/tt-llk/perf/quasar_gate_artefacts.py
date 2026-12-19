#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Move Quasar perf ELFs from the PR's build to the machine that simulates them.

``pack SRC DST``: copy from a ``tt-llk-build`` tree only the files a ``--compile-consumer`` run
reads, with debug sections stripped. ``check DIR...``: refuse a tree that holds anything else.

The simulating machine runs only the base commit's code, and these files are the only thing it
takes from the PR. Its harness reads them as data: ELFs it loads into the simulator, empty
"build complete" markers, and profiler marker strings. Nothing in them is run on the host.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

HEX = r"[0-9a-f]{64}"
# Standalone tests, and the per-run-type sources of fused tests.
SRC = r"sources/(quasar|fused_tests|fused_tests/quasar)/[\w.-]+\.cpp"
ALLOWED = [
    (re.compile(rf"{SRC}/{HEX}/elf/(math|pack|sfpu|unpack)\.elf"), "elf"),
    (re.compile(rf"fused-kernels/{HEX}/kernel\.elf"), "elf"),
    (re.compile(r"shared(-profiler)?/elf/[\w.-]+\.elf"), "elf"),
    (re.compile(rf"({SRC}|fused-kernels)/{HEX}/\.build_complete"), "empty"),
    (re.compile(r"shared/obj/\.shared_complete"), "empty"),
    (
        re.compile(
            rf"profiler_meta/sources/[\w./-]+\.cpp/{HEX}/(math|pack|sfpu|unpack)\.meta\.bin"
        ),
        "meta",
    ),
]
MAX_BYTES = {"elf": 4 << 20, "empty": 0, "meta": 1 << 20}
MAX_FILES = 200_000
EM_RISCV = 243


def kind(rel):
    if ".." in rel.split("/"):
        return None
    for pattern, k in ALLOWED:
        if pattern.fullmatch(rel):
            return k
    return None


def check_file(path, k):
    size = path.stat().st_size
    if size > MAX_BYTES[k]:
        return f"{size} bytes, more than {MAX_BYTES[k]}"
    if k == "elf":
        head = path.read_bytes()[:20]
        # 32-bit little-endian RISC-V ELF.
        if (
            head[:6] != b"\x7fELF\x01\x01"
            or int.from_bytes(head[18:20], "little") != EM_RISCV
        ):
            return "not a 32-bit RISC-V ELF"
    if k == "meta":
        try:
            path.read_bytes().decode("ascii")
        except UnicodeDecodeError:
            return "not ASCII"
    return None


def pack(src, dst, objcopy):
    count = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src).as_posix()
        k = kind(rel)
        if k is None or path.is_symlink() or not path.is_file():
            continue
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if k == "elf":
            subprocess.run([objcopy, "--strip-debug", str(path), str(out)], check=True)
        else:
            shutil.copyfile(path, out)
        count += 1
    print(f"packed {count} files from {src} to {dst}")


def check(root):
    errors, count = [], 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir() and not path.is_symlink():
            continue
        count += 1
        if path.is_symlink() or not path.is_file():
            errors.append(f"{rel}: not a regular file")
            continue
        k = kind(rel)
        why = "not an allowed path" if k is None else check_file(path, k)
        if why:
            errors.append(f"{rel}: {why}")
    if count > MAX_FILES:
        errors.append(f"{count} files, more than {MAX_FILES}")
    return count, errors


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--objcopy", required=True)
    c = sub.add_parser("check")
    c.add_argument("roots", type=Path, nargs="+")
    a = ap.parse_args()

    if a.cmd == "pack":
        pack(a.src, a.dst, a.objcopy)
        return
    failed = False
    for root in a.roots:
        count, errors = check(root)
        # Paths come from the PR's run: repr() keeps a crafted name on one line, so it cannot
        # start a line that GitHub reads as a workflow command.
        for e in errors[:20]:
            print(repr(e), file=sys.stderr)
        print(f"{root}: {count} files, {len(errors)} refused")
        failed |= bool(errors) or count == 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
