# SPDX-License-Identifier: Apache-2.0
"""CPU tests for overlapping prompt content on a preempted decode."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ..tt.prefix.cache import PrefixCache
from . import check_resume_hit as probe
from .launch import options
from .prompt_kv import install


class IDs(list):
    __hash__ = object.__hash__
    __eq__ = object.__eq__


class TestResume(unittest.TestCase):
    def test_hit(self):
        cache = PrefixCache(SimpleNamespace(capacity=3, copy=lambda *a, **k: None))
        tokens = torch.arange(517)
        cache.save(0, tokens[:352])
        cache.save(1, tokens[:448])
        plugin = SimpleNamespace(prefix_hit_clip=cache.clip)

        class Coordinator:
            def cache_blocks(self, *args):
                raise AssertionError("Unexpected publication")

        class Manager:
            empty_kv_cache_blocks = ()

            def truncate_computed_blocks(self, blocks, n):
                return blocks[: n // 32]

            def get_computed_blocks(self, req):
                n = plugin.prefix_hit_clip(req.all_token_ids, 512)
                return tuple(range(n // 32)), n, 97

        lookup = Manager.get_computed_blocks
        obj = Manager()
        req = SimpleNamespace(all_token_ids=IDs(tokens.tolist()), num_prompt_tokens=383)
        self.assertEqual(obj.get_computed_blocks(req)[1], 448)
        release = install(Coordinator, plugin, prompt_only=True, manager=Manager)
        self.addCleanup(release)
        self.assertEqual(obj.get_computed_blocks(req), (tuple(range(11)), 352, 97))
        pinned = cache.pins[req.all_token_ids]
        self.assertEqual(pinned, cache.slots[tokens[:352].int().numpy().tobytes()])
        req.num_prompt_tokens = 448
        self.assertEqual(obj.get_computed_blocks(req)[1], 448)
        req.num_prompt_tokens = 31
        self.assertEqual(obj.get_computed_blocks(req), ((), 0, 97))
        plugin.prefix_hit_clip = lambda ids, count: 448
        self.assertEqual(obj.get_computed_blocks(req)[1], 448)
        release()
        self.assertIs(Manager.get_computed_blocks, lookup)

    def test_probe(self):
        for control in (True, False):
            case = dict(
                steps=dict(decode_buckets={2: 40}),
                preemptions=1,
                replay=65 if control else 130,
                spans=[(352, 383), (448, 449), (448 if control else 352, 513)],
            )
            probe.verify(case, control)
            with self.assertRaises(AssertionError):
                probe.verify(case, not control)
            with self.assertRaises(AssertionError):
                probe.verify(dict(case, replay=64), control)
            with (
                patch("sys.argv", ["probe", "test"] + (["--no-resume-hit-cap"] if control else [])),
                patch.object(probe.torch, "load", return_value={"input_ids": torch.arange(512)}),
                patch.object(probe, "server") as server,
                patch.object(probe, "run"),
            ):
                probe.main()
                self.assertEqual(options(server.call_args.args[0]).no_resume_hit_cap, control)
