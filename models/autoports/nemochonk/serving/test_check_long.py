# SPDX-License-Identifier: Apache-2.0
"""CPU-only replay checks with a mock prefix-aware server."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from . import check_long
from .trajectory import digest, overlap


class TestLong(unittest.TestCase):
    def test_replay(self):
        cache = []

        def fake(base, prompt, count, timeout):
            cached = max((overlap(old, prompt) for old in cache), default=0)
            cache.append(prompt)
            return dict(
                tokens=list(range(count)),
                prompt_sha256=digest(prompt),
                prompt_length=len(prompt),
                cached=cached,
                id="id",
                start_ns=0,
                end_ns=1,
            )

        args = SimpleNamespace(
            compare=None,
            users=6,
            long_prompt=383,
            long_output=64,
            stagger_ms=1,
            session_output=4,
            replay_only=False,
            context=1024,
            request_timeout=10,
        )
        source = list(range(768))
        turns = [dict(prompt=list(range(n)), output=[1, 2, 3], id=str(n)) for n in (100, 133, 196)]
        with (
            TemporaryDirectory() as tmp,
            patch.object(check_long, "request", fake),
            patch.object(check_long, "reset", lambda base: cache.clear()),
        ):
            path = Path(tmp) / "long.json"

            def run():
                cache.clear()
                return check_long.probe(None, args, source, turns, path=path)

            self.assertEqual(run(), 352 + 96 + 128)
            accepted = json.loads(path.read_text())
            self.assertEqual(accepted["rows"]["turn_2"]["cached"], 128)
            self.assertEqual(accepted["rows"]["extension_cold"]["cached"], 0)
            args.compare = Path(tmp)
            self.assertEqual(run(), 576)
            accepted["rows"]["batch_0"]["tokens"][3] = 5
            path.write_text(json.dumps(accepted))
            with self.assertRaisesRegex(AssertionError, "token 3"):
                run()

    def test_limits(self):
        jobs = check_long.schedule(list(range(33000)), 10, 30771, 10241)
        self.assertEqual(len(jobs), 10)
        self.assertEqual(sum(n > 10000 for _, n in jobs), 2)
        with self.assertRaises(ValueError):
            check_long.schedule([0] * 512, 6, 257, 64)
