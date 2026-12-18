# SPDX-License-Identifier: Apache-2.0
"""CPU checks for prompt-only block publication, diagnostics and the HTTP control."""

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import check_prompt_kv
from .launch import options
from .prompt_kv import PageAudit, install


class Publication(unittest.TestCase):
    def scenario(self, prompt_only):
        stream = io.StringIO()
        audit = PageAudit(stream)
        manager = SimpleNamespace(enable_caching=True, block_size=32, req_to_blocks={}, num_cached_block={})
        # Map duplicate hashes to blocks in insertion order just as vLLM's
        # BlockHashToBlockMap does. Tokens are identical for each prefix.
        available = {}
        plugin = SimpleNamespace(prefix_hit_clip=object())

        class Coordinator:
            single_type_managers = [manager]

            def cache_blocks(self, request, num_computed_tokens):
                rid = request.request_id
                count = num_computed_tokens // 32
                for i in range(manager.num_cached_block[rid], count):
                    block = manager.req_to_blocks[rid][i]
                    block.block_hash = i
                    available.setdefault(i, []).append(block)
                manager.num_cached_block[rid] = count
                return count

        original = Coordinator.cache_blocks
        release = install(Coordinator, plugin, prompt_only=prompt_only, audit=audit)
        self.addCleanup(release)
        coord = Coordinator()

        def begin(rid, cached, n, offset):
            manager.num_cached_block[rid] = cached
            manager.req_to_blocks[rid] = [available[i][0] for i in range(cached)] + [
                SimpleNamespace(block_id=i + offset, block_hash=None) for i in range(cached, 10)
            ]
            return SimpleNamespace(request_id=rid, num_prompt_tokens=n)

        a = begin("A", 0, 49, 0)
        self.assertEqual(coord.cache_blocks(a, 16), 0)
        self.assertEqual(coord.cache_blocks(a, 49), 1)
        self.assertEqual(coord.cache_blocks(a, 96), 1 if prompt_only else 3)
        self.assertEqual(len(manager.req_to_blocks["A"]), 10)
        # The second request restores only the initial prompt anchor and
        # re-prefills two blocks whose hashes were already seen on decode.
        b = begin("B", 1, 157, 10)
        self.assertEqual(coord.cache_blocks(b, 157), 4)
        c = begin("C", 4, 257, 20)
        self.assertEqual(coord.cache_blocks(c, 257), 8)
        audit.logits(torch.zeros(262144, dtype=torch.float32))
        events = list(map(json.loads, stream.getvalue().splitlines()))
        hit = next(e for e in events if e["event"] == "hit" and e["request"] == "C")
        result = check_prompt_kv.inspect([hit, events[-1]], dict(cached=128, prompt_length=257))
        self.assertEqual(result["generated_hits"], {} if prompt_only else {"1": [1, "A"], "2": [2, "A"]})
        self.assertEqual(sum(e["event"] == "published" for e in events), int(not prompt_only))

        # An unrelated engine sees the ordinary class method behavior.
        plugin.prefix_hit_clip = object()
        self.assertEqual(coord.cache_blocks(c, 320), 10)
        release()
        self.assertIs(Coordinator.cache_blocks, original)

    def test_prior_duplicate_leaks_generated_page(self):
        self.scenario(False)

    def test_prompt_only_preserves_prefill_pages(self):
        self.scenario(True)

    def test_replay_tool_context(self):
        before = dict(prompt=[1, 2], output=[3, 4, 5])
        after = dict(prompt=[1, 2, 3, 4, 5, 8, 9])
        self.assertEqual(check_prompt_kv.extend(before, after, [1, 2], [6, 7]), [1, 2, 6, 7, 8, 9])
        with self.assertRaises(ValueError):
            check_prompt_kv.extend(before, dict(prompt=[1, 2, 8, 9]), [1, 2], [6])

    def test_gate_configuration(self):
        self.assertFalse(options([]).prefix_prompt_only)
        self.assertTrue(options(["--prefix-slots", "16"]).prefix_prompt_only)
        self.assertFalse(options(["--prefix-slots", "16", "--prefix-generated"]).prefix_prompt_only)
        self.assertTrue(options(["--prefix-slots", "16", "--prefix-tail"]).prefix_prompt_only)
        self.assertTrue(options(["--prefix-slots", "16", "--prefix-prompt-only"]).prefix_prompt_only)
        for flags in (
            ["--prefix-prompt-only"],
            ["--prefix-slots", "16", "--no-prefix-prompt-only"],
            ["--dev-mode", "--prefix-slots", "16", "--no-prefix-prompt-only"],
            [
                "--dev-mode",
                "--prefix-slots",
                "16",
                "--no-prefix-prompt-only",
                "--prefix-prompt-only",
                "--audit-prefix-pages",
                "log",
            ],
            ["--prefix-slots", "16", "--prefix-prompt-only", "--prefix-generated"],
            ["--prefix-slots", "16", "--audit-prefix-pages", "log"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(flags)

    def test_consumed_flags(self):
        from ..tt.cache_size import feature_flags

        base = ["--prefix-slots", "32", "--users", "8", "--prefix-consumed"]
        cfg = options(base)
        self.assertTrue(cfg.prefix_prompt_only and cfg.prefix_consumed)
        self.assertIn("--prefix-consumed", feature_flags(cfg))
        for flags in (
            ["--prefix-consumed"],
            [*base, "--prefix-generated"],
            [*base, "--users", "12", "--prefix-retire"],
            [*base, "--dev-mode", "--audit-prefix-pages", "log", "--no-prefix-prompt-only"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(flags)

    def test_retirement_flags(self):
        base = ["--prefix-slots", "16", "--prefix-retire"]
        for n in range(12, 17):
            self.assertTrue(options([*base, "--users", str(n)]).prefix_retire)
        for flags in (
            ["--prefix-retire"],
            [*base, "--users", "11"],
            [*base, "--prefix-generated"],
            [*base, "--dev-mode", "--audit-prefix-pages", "log", "--no-prefix-prompt-only"],
        ):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(flags)

    def test_http_launch(self):
        class Captured(Exception):
            pass

        for extra in ([], ["--negative-control"], ["--users", "16", "--prefix-retire"]):
            with (
                patch("sys.argv", ["check_prompt_kv", "--load-log", "source", *extra]),
                patch.object(check_prompt_kv, "load_turns", return_value=[{}, {}, {}]),
                patch.object(check_prompt_kv, "server", side_effect=Captured) as server,
                self.assertRaises(Captured),
            ):
                check_prompt_kv.main()
            args = options(server.call_args.args[0])
            self.assertEqual(
                (args.prefix_slots, args.prefix_prompt_only, args.pack_prefill),
                (16, "--negative-control" not in extra, 0),
            )
            self.assertEqual(args.prefix_retire, "--prefix-retire" in extra)
            self.assertFalse(args.prefix_generated)
            self.assertTrue(args.dev_mode)
            self.assertIsNotNone(args.audit_prefix_pages)
