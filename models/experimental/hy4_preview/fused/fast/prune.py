#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The clean-up rule of the fast server's two stores (standard library only; ``fast.sh prune``, and fastd runs it at
its start and after a window's end, at most every 6 hours).

    snapshots   HY4_FAST_SNAP/<sha>           one directory a candidate content; its mtime is its last USE (the worker
                                              touches it at every request)
    JIT cache   HY4_FAST_JIT/*/kernels/<kernel>/<build key>/   one directory a kernel a snapshot (and the stock
                                              kernels' of the server's tree); last use = the newest access or
                                              modification time of a file in it

Rule: whatever was not used for HY4_FAST_KEEP_DAYS days (7) goes; then, while the JIT cache holds more than
HY4_FAST_JIT_GB (30), its least recently used kernel directories go. Firmware and precompiled headers are never
touched. A kernel directory removed too early costs one compile at its next use; a window that has read an ELF keeps
it in memory, so removing under an open window is harmless. ``--dry`` only reports.
"""

import os
import shutil
import sys
import time

SNAP = os.environ.get("HY4_FAST_SNAP", "/mnt/data/zni/hy4/kernel/fast-snap")
JIT = os.environ.get("HY4_FAST_JIT", "/mnt/data/zni/hy4/kernel/jit-cache-fast")
KEEP = float(os.environ.get("HY4_FAST_KEEP_DAYS", "7")) * 86400
CAP = float(os.environ.get("HY4_FAST_JIT_GB", "30")) * (1 << 30)


def tree(path):
    """(bytes, newest access or modification time) of a directory."""
    size, last = 0, 0.0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            size += st.st_size
            last = max(last, st.st_atime, st.st_mtime)
    return size, last


def main() -> int:
    dry, now = "--dry" in sys.argv, time.time()
    gone = {"snapshots": 0, "kernel dirs": 0, "bytes": 0}
    if os.path.isdir(SNAP):
        for name in os.listdir(SNAP):
            path = os.path.join(SNAP, name)
            try:
                old = now - os.stat(path).st_mtime > KEEP
            except OSError:
                continue
            if old or ".tmp" in name and now - os.stat(path).st_mtime > 3600:
                gone["snapshots"] += 1
                if not dry:
                    shutil.rmtree(path, ignore_errors=True)
    dirs = []
    if os.path.isdir(JIT):
        for build in os.listdir(JIT):
            kernels = os.path.join(JIT, build, "kernels")
            if not os.path.isdir(kernels):
                continue
            for kernel in os.listdir(kernels):
                base = os.path.join(kernels, kernel)
                if not os.path.isdir(base):
                    continue
                for key in os.listdir(base):
                    path = os.path.join(base, key)
                    if os.path.isdir(path):
                        size, last = tree(path)
                        dirs.append((last or os.stat(path).st_mtime, size, path))
    total = sum(size for _, size, _ in dirs)
    for last, size, path in sorted(dirs):
        if now - last > KEEP or total > CAP:
            gone["kernel dirs"] += 1
            gone["bytes"] += size
            total -= size
            if not dry:
                shutil.rmtree(path, ignore_errors=True)
    print(
        f"prune{' (dry)' if dry else ''}: {gone['snapshots']} snapshots and {gone['kernel dirs']} kernel directories "
        f"({gone['bytes'] / (1 << 20):.0f} MB) not used for {KEEP / 86400:.0f} days or over the cap; the JIT cache holds "
        f"{len(dirs) - gone['kernel dirs']} kernel directories, {total / (1 << 30):.2f} GB (cap {CAP / (1 << 30):.0f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
