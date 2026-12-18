# SPDX-License-Identifier: Apache-2.0
"""Check the API, benchmark and direct-run L1 budget on CPU."""

import argparse
import json
import unittest
from tempfile import TemporaryDirectory

from ..tt.dispatch import ring_option, worker_l1_size
from .launch import command, options
from .sweep import flags, settings


class TestDispatch(unittest.TestCase):
    def test_worker_budget(self):
        benchmark = argparse.ArgumentParser()
        ring_option(benchmark)
        p = argparse.ArgumentParser()
        settings(p, context=4096)
        for args, kib, size in (
            ([], 133, 1394784),
            (["--ring-kib", "101"], 101, 1427552),
            (["--ring-kib", "133"], 133, 1394784),
            (["--ring-kib", "69"], 69, 1460320),
        ):
            values = benchmark.parse_args(args)
            self.assertEqual(worker_l1_size(values.ring_kib), size)
            low = options(flags(p.parse_args(args)))
            self.assertEqual(low.ring_kib, kib)
            with TemporaryDirectory() as temp:
                _, cmd = command(low, temp)
                tt = json.loads(cmd[cmd.index("--additional-config") + 1])["tt"]
                self.assertEqual(tt["worker_l1_size"], size)

    def test_too_small(self):
        with self.assertRaises(ValueError):
            worker_l1_size(32)
