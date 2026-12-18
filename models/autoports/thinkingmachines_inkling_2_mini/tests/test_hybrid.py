# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage of the optional hybrid adapter."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from ..serving.counters import read_counts
from ..tt import hybrid
from ..tt.generator_vllm import VOCAB
from ..tt.hybrid_layout import allocation, check_pages, group_tables, refresh_pages
from .history import History


def tables(rows=2, cols=32):
    return torch.arange(1, rows * 6 * cols + 1, dtype=torch.int32).reshape(rows, 6, cols)


def layers(groups):
    return [groups[:, i % 6].clone() for i in range(48)]


def specs(n):
    return [((n, 2, 128, 128), torch.bfloat16, i // 6) for i in range(48)]


class Layout(unittest.TestCase):
    def test_grouping(self):
        src = tables()
        per_layer = layers(src)
        self.assertTrue(torch.equal(group_tables(per_layer, 1), src[:1]))
        per_layer[46][1, 0] += 1
        with self.assertRaises(ValueError):
            group_tables(per_layer, 2)
        per_layer[46] = per_layer[4]
        self.assertTrue(torch.equal(group_tables(per_layer, 2), src))
        with self.assertRaises(ValueError):
            group_tables(per_layer[:-1], 2)

    def test_alloc(self):
        self.assertEqual(allocation(specs(9232)), 9232)
        bad = specs(16)
        bad[5] = bad[6]
        with self.assertRaises(ValueError):
            allocation(bad)
        with self.assertRaises(ValueError):
            allocation(specs(16)[:-1])

    def test_eviction(self):
        data = tables()
        pos = torch.tensor([2048, -1])
        data[1] = 0
        data[0, :5, :8] = 0
        data[0, :5, 0] = 9999
        check_pages(data, pos, 390)
        # Last token of the oldest page just fell outside the 1024-token window.
        check_pages(data, torch.tensor([2047, -1]), 390)
        with self.assertRaises(ValueError):
            check_pages(data, torch.tensor([2046, -1]), 390)
        data[0, 5, 0] = 0
        with self.assertRaises(ValueError):
            check_pages(data, pos, 390)
        check_pages(data, torch.tensor([-1, -1]), 390)

    def test_prefill_history(self):
        data = tables()
        pos = torch.tensor([4095, 4095])
        starts = torch.tensor([2048, 2049])
        data[:, :5, :8] = 0
        check_pages(data, pos, 385, starts=starts)
        data[1, 4, 8] = 0
        check_pages(data, pos, 385)
        with self.assertRaises(ValueError):
            check_pages(data, pos, 385, starts=starts)
        with self.assertRaises(ValueError):
            check_pages(data, torch.tensor([4096, -1]), 385)

    def test_last_page(self):
        data = torch.zeros(1, 6, 8192, dtype=torch.int32)
        data[0, 5] = torch.arange(1, 8193)
        data[0, :5, -8:] = torch.arange(8193, 8193 + 40).view(5, 8)
        check_pages(data, torch.tensor([1048575]), 9232)
        with self.assertRaises(ValueError):
            check_pages(data, torch.tensor([1048574]), 9232)

    def test_history(self):
        leases = History(8192, 1024, 2, hybrid=True)
        # Physical page reuse rotates to a different group after 17 pages.
        self.assertEqual(leases.pages[0, 1, 0], leases.pages[0, 0, 17])
        for start in (0, 127, 128, 1023, 2047, 2048, 2176, 4095, 7168):
            positions = torch.tensor([start + 1023] * 2)
            data = leases.inputs([start] * 2, [start + 1024] * 2, [0, 1])
            packed = group_tables(data["page_tables_per_layer"], 2)
            check_pages(packed, positions, leases.count, starts=torch.tensor([start] * 2))
            active = packed[packed > 0]
            self.assertEqual(len(active), len(active.unique()))
        leases.share(0, 1, 2048)
        shared = leases.inputs([2048] * 2, [2175] * 2, [1, 0])
        packed = group_tables(shared["page_tables_per_layer"], 2)
        self.assertTrue(torch.equal(packed[0, :, :16], packed[1, :, :16]))
        self.assertFalse((packed[0, :, 16] == packed[1, :, 16]).any())

    def test_refresh(self):
        generator = Mock()
        plan = Mock()
        data = tables()
        active = torch.tensor([1, 0])
        pos = torch.tensor([128, 42])
        refresh_pages(generator, plan, data, active, pos)
        actual, positions = generator._check_pages.call_args.args
        self.assertTrue(torch.equal(actual, data.flip(0)))
        self.assertTrue(torch.equal(pos, positions))
        self.assertIs(plan.update_pages.call_args.args[0], actual)
        plan.update.assert_not_called()


class Adapter(unittest.TestCase):
    def test_forwards(self):
        generator = Mock()
        generator.prefill.return_value = torch.zeros(1, VOCAB)
        adapter = hybrid.Inkling2ForCausalLM(generator)
        with (
            patch.object(hybrid, "_async_decode") as async_factory,
            patch.dict(os.environ, {"INKLING_SAMPLING_COUNTS": ""}),
        ):
            cache = adapter.allocate_kv_cache_per_layer(specs(390))
        generator.allocate_cache.assert_called_once_with(390, 128, hybrid=True)
        async_decode = async_factory.return_value
        async_decode.width = 1
        async_decode.steps = {"full": 0, "host": 0, "filtered": 0}
        data = tables()
        inputs = dict(
            tokens=torch.tensor([[2]], dtype=torch.int32),
            start_pos=[0],
            kv_cache=cache,
            page_table=data[:, 0],
            page_tables_per_layer=layers(data),
        )
        result = adapter.prefill_forward(prompt_lens=[1], **inputs)
        self.assertEqual(result.shape, (1, 1, VOCAB))
        self.assertTrue(torch.equal(generator.prefill.call_args.args[-1], data[:1]))
        adapter.decode_forward(**inputs)
        self.assertTrue(torch.equal(async_decode.decode.call_args.kwargs["page_table"], data[:1]))
        inputs.update(tokens=None, start_pos=None)
        adapter.decode_forward(reload_inputs=False, reload_page_table=True, **inputs)
        self.assertTrue(torch.equal(async_decode.decode.call_args.kwargs["page_table"], data[:1]))
        adapter.decode_forward(reload_inputs=False, **inputs)
        self.assertIsNone(async_decode.decode.call_args.kwargs["page_table"])

    def test_counters(self):
        with tempfile.TemporaryDirectory() as root:
            counter_file = Path(root) / "counts"
            adapter = hybrid.Inkling2ForCausalLM(Mock())
            with (
                patch.object(hybrid, "_async_decode") as factory,
                patch.dict(os.environ, {"INKLING_SAMPLING_COUNTS": str(counter_file)}),
            ):
                cache = adapter.allocate_kv_cache_per_layer(specs(390))
            factory.return_value.steps = {"host": 1, "full": 2, "filtered": 3}
            data = tables()
            try:
                adapter.decode_forward(
                    tokens=torch.tensor([[2]], dtype=torch.int32),
                    start_pos=[0],
                    kv_cache=cache,
                    page_table=data[:, 0],
                    page_tables_per_layer=layers(data),
                )
                self.assertEqual(read_counts(counter_file), {"host": 1, "full": 2, "filtered": 3, "prefill_tokens": 0})
            finally:
                adapter.release_persistent_capture()

    def test_disabled_manager(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_hidden_layers=48), get_sliding_window=lambda: 1024
            ),
            cache_config=SimpleNamespace(block_size=128),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        )
        with self.assertRaises(ValueError):
            hybrid.Inkling2ForCausalLM.get_kv_cache_spec(config)
