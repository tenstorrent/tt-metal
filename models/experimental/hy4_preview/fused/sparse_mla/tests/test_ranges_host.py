# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host only: the RANGE form of a row's selection (kernels/sm_common.hpp row_range, compiled on the host:
tests/host_ranges.cpp) against the stripe rows of the positions [max(start, top + 1 - cap), top] that a chip owns,
computed position by position with fused/kv_store's own arithmetic: they are exactly first .. first + n - 1."""

import random
import subprocess
from pathlib import Path

from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames

HERE = Path(__file__).parent
IDLE = 0xFFFFFFFF


def expected(top, start, chip, cap):
    if top >= 1 << 27 or start > top:
        return []
    lo = max(start, top + 1 - cap)
    return [kv_frames.stripe_row(p) for p in range(lo, top + 1) if kv_frames.chip_of(p) == chip]


def test_row_range(tmp_path):
    exe = tmp_path / "host_ranges"
    # (SAST: the command is this test's own (a helper it built or the tree's launcher); no outside input reaches it)
    # bearer:disable python_lang_os_command_injection
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-o", str(exe), str(HERE / "host_ranges.cpp")], check=True
    )
    rng = random.Random(5)
    cases = [
        (IDLE, 0, 3, 2048),
        (0, 0, 0, 2048),
        (0, 0, 1, 2048),
        (2047, 0, 31, 2048),
        (2048, 0, 0, 2048),
        (5, 9, 0, 2048),
    ]
    for _ in range(4000):
        # (SAST: this generator makes test data or a delay, never a secret or an identifier; a reproducible one is wanted)
        # bearer:disable python_lang_weak_random
        top = rng.choice([rng.randrange(0, 5000), rng.randrange(0, 1 << 20), rng.randrange(4000, 4200)])
        # bearer:disable python_lang_weak_random
        start = rng.choice([0, rng.randrange(0, top + 2), max(0, top - rng.randrange(0, 3000))])
        # bearer:disable python_lang_weak_random
        cases.append((top, start, rng.randrange(32), rng.choice([2048, 2048, 128, 1])))
    text = "".join(f"{t} {s} {c} {k}\n" for t, s, c, k in cases)
    # bearer:disable python_lang_os_command_injection
    out = subprocess.run([str(exe)], input=text, capture_output=True, text=True, check=True).stdout.split("\n")
    total = 0
    for (top, start, chip, cap), line in zip(cases, out):
        first, n = (int(v) for v in line.split())
        rows = expected(top, start, chip, cap)
        assert n == len(rows) and (n == 0 or rows == list(range(first, first + n))), (top, start, chip, cap, first, n)
        assert n <= cap
        total += n
    # the chips' ranges of a row are a partition of its positions
    for top, start in ((45608, 0), (3004, 2990), (1 << 19, 100), (2047, 0)):
        lo = max(start, top + 1 - 2048)
        ns = [len(expected(top, start, c, 2048)) for c in range(32)]
        assert sum(ns) == top + 1 - lo
    print(
        f"HY4_SM ranges host: {len(cases)} (top, start, chip, cap) cases, {total} rows: first .. first + n - 1 as wanted"
    )
