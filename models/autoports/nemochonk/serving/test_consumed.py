# SPDX-License-Identifier: Apache-2.0
"""CPU-only consumed snapshot policy, including scheduler owners and competing histories."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from ..tt.prefix.cache import PrefixCache
from .adapter import NemoChonkForCausalLM
from .project_eval import Agents, IDs


def bank(size):
    return SimpleNamespace(capacity=size, copy=Mock())


def save(cache, index):
    cache.save(0, torch.arange(64) + index)
    cache.release(0)


class TestConsumed(unittest.TestCase):
    def test_unused_prompt_survives_only_with_opt_in(self):
        for enabled in (False, True):
            cache = PrefixCache(bank(2), consumed=enabled)
            save(cache, 1)
            save(cache, 2)
            reader = IDs(range(96), 0)
            self.assertEqual(cache.clip(reader, 64), 0)
            reader = IDs(range(2, 98), 0)
            self.assertEqual(cache.clip(reader, 64), 64)
            cache.restore(0, torch.arange(64) + 2)
            cache.release(0)
            self.assertIn(reader, cache.pins)
            self.assertEqual(cache.retired, 0)
            del reader
            save(cache, 3)
            self.assertEqual(cache.clip(IDs(range(1, 97), 0), 64), 64 if enabled else 0)
            self.assertEqual(cache.clip(IDs(range(2, 98), 0), 64), 0 if enabled else 64)
            self.assertFalse(cache.secondary)

    def test_cancel_and_contested_restore(self):
        cache = PrefixCache(bank(1), consumed=True)
        save(cache, 0)
        left, right = IDs(range(100), 0), IDs(range(101), 0)
        self.assertEqual(cache.clip(left, 64), 64)
        cache.restore(0, torch.arange(64))
        # A consumed key still admits exact hits under the physical limit.
        self.assertEqual(cache.clip(right, 32), 0)
        self.assertEqual(cache.clip(right, 64), 64)
        self.assertEqual(len(cache.pins), 2)
        del left
        save(cache, 1)
        self.assertEqual(cache.skipped, 1)
        self.assertIn(right, cache.pins)
        cache.restore(1, torch.arange(64))
        self.assertIn(right, cache.pins)
        self.assertEqual(cache.reused, 128)
        del right
        save(cache, 1)
        self.assertFalse(cache.pins)
        self.assertFalse(cache.secondary)
        self.assertEqual(cache.clip(IDs(range(101), 0), 64), 0)
        with self.assertRaises(RuntimeError):
            cache.restore(1, torch.arange(64))

    def test_interrupted_submission(self):
        cache = PrefixCache(bank(2), consumed=True)
        save(cache, 0)
        owner = IDs(range(96), 0)
        self.assertEqual(cache.clip(owner, 64), 64)
        cache.store.copy.side_effect = RuntimeError("failed copy")
        with self.assertRaisesRegex(RuntimeError, "failed copy"):
            cache.restore(0, torch.arange(64))
        self.assertFalse(cache.secondary)
        self.assertEqual(cache.restores, 0)
        self.assertIn(owner, cache.pins)

    def test_delayed_history(self):
        # One busy agent fills the pool while its peer waits on a tool.
        tasks = [
            [(0, range(64 + i * 32), 2) for i in range(7)],
            [(0, range(64), 2), (4, range(96), 2)],
        ]
        a, b = [Agents(tasks, 2, 3, count=2, pressure=True, consumed=flag).run() for flag in (False, True)]
        self.assertEqual((a["misses"], b["misses"]), (1, 0))
        self.assertEqual(b["restored"] - a["restored"], 64)
        self.assertEqual(a["prompt"], b["prompt"])
        self.assertEqual(a["output"], b["output"])
        self.assertEqual((b["skipped"], b["retired_pins"], b["missing_physical_turns"]), (0, 0, 0))

    def test_adapter_opt_in(self):
        for incompatible in ({"retire": True}, {"generated": True}):
            with self.assertRaises(ValueError):
                PrefixCache(bank(2), consumed=True, **incompatible)
        modules = {
            PrefixCache.__module__.rsplit(".", 1)[0] + ".state": SimpleNamespace(StateStore=lambda *args: bank(32)),
            "vllm_tt_plugin": SimpleNamespace(),
            "vllm.v1.core.kv_cache_coordinator": SimpleNamespace(KVCacheCoordinator=object),
            "vllm.v1.core.kv_cache_manager": SimpleNamespace(KVCacheManager=object),
        }
        generator = SimpleNamespace(runtime=SimpleNamespace(mesh=None), allocate_kv_cache=lambda *args: {})
        model = NemoChonkForCausalLM(generator, 8, 128)
        model.prefix_slots = 32
        with patch.dict(sys.modules, modules), patch.dict(
            os.environ, {"NEMO_PREFIX_PROMPT_ONLY": "1"}, clear=True
        ), patch(__package__ + ".prompt_kv.install"):
            model.allocate_kv_cache((16392, 1, 32, 256), None, None)
            self.assertFalse(generator.prefix.consumed)
            os.environ["NEMO_PREFIX_CONSUMED"] = "1"
            model.allocate_kv_cache((16392, 1, 32, 256), None, None)
            self.assertTrue(generator.prefix.consumed)
            os.environ["NEMO_PREFIX_PROMPT_ONLY"] = "0"
            with self.assertRaises(ValueError):
                model.allocate_kv_cache((16392, 1, 32, 256), None, None)
