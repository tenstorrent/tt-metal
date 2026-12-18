# SPDX-License-Identifier: Apache-2.0
"""CPU smoke tests of the HTTP packed-workload evidence and ID checks."""

import io
import json
import sys
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

from . import check_packed as probe


def step(lengths):
    return dict(
        step="prefill",
        starts=[0] * len(lengths),
        ends=lengths,
        final=[True] * len(lengths),
        packed_groups=1,
        packed_rows=sum(n <= 128 for n in lengths),
    )


class PackedHTTP(unittest.TestCase):
    def test_crossed_rows(self):
        for lengths, expected in zip(probe.MIXED, (15, 9), strict=True):
            row = step(lengths)
            self.assertEqual(probe.crossed_rows(row), expected)
            for bad in (
                dict(starts=[32] + [0] * 15),
                dict(final=[False] + [True] * 15),
                dict(packed_groups=2),
                dict(packed_rows=expected - 1),
                dict(ends=sorted(lengths)),
            ):
                self.assertEqual(probe.crossed_rows({**row, **bad}), 0)
        self.assertEqual(probe.crossed_rows(step([128] * 16)), 0)

    def test_dry_run(self):
        argv = ["check_packed", "unused", "--dry-run", "--pack-prefill", "16", "--pack-gdp", "--pack-mixed"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out:
            probe.main()
        self.assertEqual(json.loads(out.getvalue())["mixed_prompt_lengths"], list(probe.MIXED))

    def test_narrow_segmented(self):
        for width in (4, 8):
            argv = ["check_packed", "unused", "--dry-run", "--pack-prefill", str(width), "--pack-gdp"]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out:
                probe.main()
            profile = json.loads(out.getvalue())
            self.assertIn("--pack-gdp", profile["flags"])
            self.assertEqual(profile["flags"][profile["flags"].index("--pack-prefill") + 1], str(width))
            self.assertNotIn("mixed_prompt_lengths", profile)
            self.assertIn(width if width == 8 else 16, {p["users"] for p in profile["points"]})

    def test_mixed_seeded(self):
        args = SimpleNamespace(pack_prefill=16, users=16, generate=128, timeout=30)
        ids = list(range(1000))
        with TemporaryDirectory() as folder, chdir(folder), redirect_stdout(io.StringIO()):
            stats = Path("steps.jsonl")
            stats.touch()
            lock = Lock()
            for lengths in probe.MIXED:
                remaining = sum(n != 128 for n in lengths)
                serial = [[i] * 128 for i in range(16)]
                control = [probe.make_prompt(ids, 128, 1, i) for i in range(16)], serial

                def complete(base, prompt, count, timeout, **policy):
                    nonlocal remaining
                    i = policy["seed"] - 1731
                    self.assertEqual(len(prompt), lengths[i])
                    with lock:
                        if remaining:
                            self.assertNotEqual(len(prompt), 128)
                            remaining -= 1
                        elif i == 0:
                            with stats.open("a") as out:
                                print(json.dumps(step(lengths)), file=out)
                    return [i] * count

                with patch.object(probe, "complete", complete):
                    _, reference = probe.compare("", args, ids, stats, True, lengths=lengths, control=control)
                    self.assertEqual(reference, serial)
