# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Host checks. Run as a unittest module with tt-d-gen/tools on PYTHONPATH for native transfer tests."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

import ttnn
from models.demos.common.prefill.runners.migration import serialize_prebuilt_kv_chunk_table
from models.demos.deepseek_v3_d_p.reference.glm_5_4.schedule import pass_schedule
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tt.glm54.migration import Layout, Slab
from models.demos.deepseek_v3_d_p.tt.glm54.prefill_decode import CacheImage
from models.demos.deepseek_v3_d_p.tt.mla.indexer import indexer_layer_is_reused

try:
    from prefill_decode.service import copy_prefix
except ModuleNotFoundError as error:
    if error.name != "prefill_decode":
        raise
    copy_prefix = None


def geometry(compact, *, full=False):
    config = glm_5_4_hf_config()
    layers = 78 if full else 4
    loop = tuple(range(26, 54)) if full else (1, 2)
    index = tuple(i for i in range(layers) if not indexer_layer_is_reused(config, i)) if full else (0, 1, 3)
    chips, chunk = (32, 5120) if full else (4, 256)
    stride = 8 * chunk
    nodes = tuple(ttnn.FabricNodeId(ttnn.MeshId(3), i) for i in range(chips))
    return Layout(
        layers,
        loop,
        index,
        4 * chunk,
        chunk,
        2,
        7,
        nodes,
        Slab(1 << 20, 128, layers, stride, chunk // chips),
        Slab(1 << 24, 64, len(index), stride, chunk // chips),
        Slab(1 << 25, 128, len(loop), 32 * chips, 32) if compact else None,
    )


class Mirror(CacheImage):
    def __init__(self, layout, path, slot):
        self.layout, self.path, self.slot = layout, path, slot
        self.devices = {(3 << 16) | i: i for i in range(len(layout.nodes))}
        self.slabs = [layout.kv, layout.keys] + ([layout.compact] if layout.compact else [])
        self.tensors = []
        self.views = [
            [
                torch.zeros(slab.layers * 2 * slab.rows // len(self.devices) // 32 * slab.size, dtype=torch.uint8)
                for _ in self.devices
            ]
            for slab in self.slabs
        ]
        serialize_prebuilt_kv_chunk_table(table=layout.table(), path=str(path))

    def restore(self, end):
        if self.layout.compact:
            self._window(end, export=False)


class Handoff(unittest.TestCase):
    def test_export_guard(self):
        from types import SimpleNamespace

        from models.demos.deepseek_v3_d_p.tt.glm54.runtime import TtGlm54Runtime, TtGlm54RuntimeConfig

        cfg = TtGlm54RuntimeConfig(num_layers=78, max_seq_len=10240, loop_passes=(1, 2))
        runtime = SimpleNamespace(hf_config=glm_5_4_hf_config(), config=cfg)
        check = TtGlm54Runtime.supports_loop_table_export.fget
        self.assertTrue(check(runtime))
        for changes in (
            dict(is_last_rank=False),
            dict(use_trace=True),
            dict(loop_passes=(2,)),
            dict(mtp_levels=1),
            dict(num_layers=28),
            dict(first_layer_idx=26),
            dict(sp_axis=1),
        ):
            runtime.config = replace(cfg, **changes)
            self.assertFalse(check(runtime))

    def test_address(self):
        l = geometry(False)
        # Independent bank enumeration across slots and layers.
        cursor = [0] * 4
        for slot in range(2):
            for layer in range(l.layers):
                for pos in range(0, l.kv.rows, 32):
                    chip = pos // 64 % 4
                    n = cursor[chip]
                    self.assertEqual(
                        l.kv.address(slot, layer, pos, 4, 7), (chip, (n % 7 << 32) + l.kv.base + (n // 7) * 128)
                    )
                    cursor[chip] += 1

    def test_window(self):
        l = geometry(True)
        for end in (0, 17, l.capacity + 32):
            with self.assertRaises(ValueError):
                list(l.live_blocks(end))
        for end in (32, 96, 128, 256, 512, 544, 768):
            for p, (physical, compact) in zip(range(max(0, end - 128), end, 32), l.live_blocks(end), strict=True):
                self.assertEqual(physical, l.capacity + 512 + p % 512)
                self.assertEqual(compact, p % 128)

    @unittest.skipUnless(copy_prefix, "add tt-d-gen/tools to PYTHONPATH")
    def test_full_schedule(self):
        schedule = pass_schedule(glm_5_4_hf_config())
        ids = schedule.ack_ids(0, len(schedule))
        self.assertEqual((len(ids), len(set(ids)), max(ids)), (106, 106, 131))
        self.assertEqual(ids[54:82], list(range(104, 132)))
        with tempfile.TemporaryDirectory() as d:
            layout = geometry(True, full=True)
            a = Mirror(layout, Path(d) / "a", 0)
            b = Mirror(layout, Path(d) / "b", 1)
            self.assertEqual({i for i, _, _ in a.expected(5120)}, set(ids))
            counts = copy_prefix(a, b, 5120, a.expected(5120))
            self.assertEqual(counts[2], 28 * 4 * 128)
            print("full schedule", len(ids), max(ids) + 1, "records", len(a.expected(5120)), counts)

    @unittest.skipUnless(copy_prefix, "add tt-d-gen/tools to PYTHONPATH")
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as d:
            for compact in (False, True):
                layout = geometry(compact)
                other = replace(layout, kv=replace(layout.kv, base=123456), keys=replace(layout.keys, base=345678))
                a = Mirror(layout, Path(d) / "a", 0)
                b = Mirror(other, Path(d) / "b", 1)
                for end in (128, 256, 512, 544, 768, 96, 32):
                    with self.subTest(compact=compact, end=end):
                        for chips in a.views[:2]:
                            for v in chips:
                                v.random_(1, 255)
                        if compact:
                            for v in a.views[2]:
                                v.zero_()
                            a._window(end, export=True)
                        copy_prefix(a, b, end, a.expected(end))
                        b.verify(a, end)
                        for chips in b.views:
                            for v in chips:
                                self.assertFalse(v[: v.numel() // 2].any())
                        if compact and end == 32:
                            self.assertFalse(b.at(2, 0, 32).any())
                        b.at(0, 1, 0).zero_()
                        with self.assertRaisesRegex(ValueError, "layer 1, position 0"):
                            b.verify(a, end)
            with self.assertRaises(RuntimeError):
                wrong = Mirror(geometry(False), Path(d) / "wrong", 1)
                copy_prefix(a, wrong, 32, a.expected(32))
