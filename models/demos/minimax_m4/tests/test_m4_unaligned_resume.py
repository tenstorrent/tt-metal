# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill runtime: resume at a 128-aligned, chunk-UNaligned start == one-pass prefill (device gate step 2
of reports/design_128_aligned_starts.md).

Slot 0: the whole prompt [0, n2) in one pass (chunk-aligned chunks). Slots 1..m: turn 1 = [0, s) cold (ragged last
chunk), turn 2 resumes at s = 5120*k + 128*j (k in {0, 3}, j in {1, 7, 39}) up to n2, so every turn-2 chunk is
rotated over the block-cyclic layout (long_context.START_ALIGN, chunk_layout.rotated_chunk_positions). One compile
serves all cases (same chunk size; buckets are warmed by compile()).
Gates per resumed slot and layer, over [0, n2): latent and pooled keys PCC >= 0.9999 vs slot 0 (chunk boundaries
differ, so only rounding may differ; byte-exact rows are counted and reported), and the last layer's output row for
token n2 - 1 PCC >= 0.9999 vs slot 0's.
NEVER RUN ON SILICON (written 2026-12-16, CPU-only round).
"""

import math
import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tests.m4_device_params import RING_8X1, pcc_report
from models.demos.minimax_m4.tt.long_context import START_ALIGN
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches

PAD = 0
BAR = 0.9999
CHUNK = 5120
STARTS = [CHUNK * k + START_ALIGN * j for k in (0, 3) for j in (1, 7, 39)]
N2 = CHUNK * 5  # past every start by more than one chunk


@pytest.mark.parametrize("num_layers", [int(os.getenv("M4_RT_LAYERS", "6"))], ids=lambda n: f"L0-{n - 1}")
@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(7200)
def test_m4_unaligned_resume(mesh_device, device_params, num_layers, m4_cfg, m4_golden):
    cfg, chunk, n2 = m4_cfg, CHUNK, N2
    assert all(s % START_ALIGN == 0 and s % chunk and s < n2 - chunk for s in STARTS)
    w = load_weights(cfg, layers=list(range(num_layers)))
    tokens = torch.randint(0, cfg.vocab, (n2,), generator=torch.Generator().manual_seed(88))
    quantum = math.lcm(chunk, 8192)  # whole chunks and bank-aligned slots (long_context)
    rc = M4RuntimeConfig(
        num_layers=num_layers,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        chunk_size=chunk,
        max_seq_len=-(-n2 // quantum) * quantum,
        num_users=1 + len(STARTS),
        mesh_shape=tuple(mesh_device.shape),
        num_links=int(os.getenv("M4_NUM_LINKS", "1")),
    )
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    kv = allocate_runtime_caches(mesh_device, cfg, rc)
    rt.compile(kv)
    rows = lambda t: ttnn.to_torch(  # noqa: E731
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1))
    ).reshape(-1, t.shape[-1])
    attn = rt.layers[0].attn
    sp = mesh_device.shape[0]

    def prefill(slot, lo, hi):
        """Chunks [lo, lo + C), ... up to hi in slot (the last padded if ragged). Returns the L(N-1) output row of
        token hi - 1 (device rows are in the chunk's rotated position order)."""
        for s in range(lo, hi, chunk):
            e = min(s + chunk, hi)
            ids = tokens[s:e].tolist() + [PAD] * (chunk - (e - s))
            ids = rotate_chunk_tokens(ids, s, sp)  # as the engine's H2D connector delivers them (identity if aligned)
            rt.taps = {}
            rt.prefill_chunk(rt.make_chunk_input(ids, s), kv, slot_id=slot, actual_start=s, actual_end=e)
        ttnn.synchronize_device(mesh_device)
        pos = attn.chunk_positions(s, chunk).reshape(-1)
        return rows(rt.taps[num_layers - 1][1])[(pos == hi - 1).nonzero().item()].float()

    for i, s in enumerate(STARTS):
        prefill(1 + i, 0, s)  # turn 1, cold, ragged last chunk
    ref_out = prefill(0, 0, n2)
    ref = [rt.read_layer_cache(kv, 0, l, n2) for l in range(num_layers)]

    bad = []
    for i, s in enumerate(STARTS):
        slot = 1 + i
        logger.info(f"slot {slot}: turn 2 resumes at {s} = {s // chunk}*{chunk} + {(s % chunk) // START_ALIGN}*128")
        out = prefill(slot, s, n2)
        ok, _ = pcc_report(f"start {s} L{num_layers - 1} out[{n2 - 1}]", ref_out, out, BAR)
        if not ok:
            bad.append(f"start {s} out")
        for l in range(num_layers):
            for name, a, b in zip(("latent", "keys"), ref[l], rt.read_layer_cache(kv, slot, l, n2)):
                exact = (a == b).all(dim=-1).sum().item()
                ok, _ = pcc_report(f"start {s} L{l}.{name} ({exact}/{a.shape[0]} rows byte-exact)", a, b, BAR)
                if not ok:
                    bad.append(f"start {s} L{l}.{name}")
    assert not bad, f"unaligned resume != one-pass: {bad}"
