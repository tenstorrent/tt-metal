# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Device-zone profile of one-row ``fused_lightning_select_kv`` across context lengths, random keys.

Uses the decode model's per-device shapes (32 indexer heads, top-512, the CSA output buffer with the
128-row sliding ring ahead of the selection). Each context runs once to fill the program cache, then
``ITERATIONS`` times after a ``ctx<tokens>`` signpost, reading the device profiler after every call so
the SEL-* zones never overflow its buffer. Run::

    python -m tracy -p -r -v -m pytest \
        tests/ttnn/unit_tests/operations/experimental/deepseek/test_fused_lightning_select_kv_zones_perf.py
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from tracy import signpost

from tests.ttnn.unit_tests.operations.experimental.deepseek.test_fused_lightning_select_kv import (
    COMPRESS_RATE,
    V4_HEAD_DIM,
    V4_INDEX_HEAD_DIM,
    V4_INDEX_TOPK,
    V4_KV_HEADS,
    _paged_inputs,
    _replicated_rm_hs,
    _rm,
    _tile,
)

pytestmark = pytest.mark.skipif(not ttnn.device.is_blackhole(), reason="indexer_score is Blackhole-only")

PAGE_BLOCK_SIZE = 64
HEADS_PER_DEVICE = 32
SLIDING_WINDOW = 128
CONTEXTS = [4096, 8192, 16384, 32768, 65536, 131072]
ITERATIONS = 3


def test_select_zones(device) -> None:
    torch.manual_seed(0)
    dim, k = V4_INDEX_HEAD_DIM, V4_INDEX_TOPK
    out_tt = _rm(torch.zeros(1, 1, SLIDING_WINDOW + k, V4_HEAD_DIM, dtype=torch.bfloat16), device, ttnn.bfloat16)
    for tokens in CONTEXTS:
        num_keys = tokens // COMPRESS_RATE
        kv_cache, page_table = _paged_inputs(1, num_keys, PAGE_BLOCK_SIZE, V4_KV_HEADS, V4_HEAD_DIM, seed=0)
        key_tt = _tile(torch.randn(page_table.numel(), 1, PAGE_BLOCK_SIZE, dim), device)
        kv_tt = _rm(kv_cache, device, ttnn.bfloat16)
        page_table_tt = _rm(page_table, device, ttnn.int32)
        query = _replicated_rm_hs(torch.randn(1, HEADS_PER_DEVICE, 1, dim), device)
        weights = _replicated_rm_hs(torch.randn(1, 1, 1, HEADS_PER_DEVICE) * dim**-0.5, device)
        cur_pos = _rm(torch.tensor([tokens - 1], dtype=torch.int32), device, ttnn.int32)

        def run():
            _, scores, *_ = ttnn.experimental.deepseek.fused_lightning_select_kv(
                query,
                key_tt,
                weights,
                kv_tt,
                page_table_tt,
                cur_pos,
                k,
                output_tensor=out_tt,
                output_row_offset=SLIDING_WINDOW,
            )
            ttnn.deallocate(scores)
            ttnn.synchronize_device(device)
            ttnn.ReadDeviceProfiler(device)

        run()
        signpost(f"ctx{tokens}")
        for _ in range(ITERATIONS):
            run()
        for t in (query, weights, cur_pos, key_tt, kv_tt, page_table_tt):
            ttnn.deallocate(t)
