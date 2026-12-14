# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill runtime: multi-turn resume == one-pass prefill (cache-continuation semantics).

Slot 0, turn 1: the first n1 tokens (ragged: the last chunk is padded to chunk_size, actual_end = n1).
Slot 1: the whole conversation in one pass (interleaved between the turns, so slot isolation is exercised too).
Slot 0, turn 2: resumes at the chunk-aligned start floor(n1 / C) * C (the ragged tail chunk is re-prefilled, the
production resume rule) up to n2.
Gates (exact, same programs on the same inputs): the per-layer latent and pooled-key caches of slot 0 after turn 2
== slot 1, and the last layer's output for the final chunk. Turn 1's valid rows [0, n1) vs slot 1 are reported
(the padded tail must not leak into earlier rows by causality). M3 test_multiturn_prefill analogue.
NEVER RUN ON SILICON (written 2026-12-14, CPU-only round).
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tests.m4_device_params import RING_8X1
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches

PAD = 0


def _first_diff(a, b):
    d = (a.float() - b.float()).abs()
    return d.max().item(), (d.flatten() > 0).sum().item()


@pytest.mark.parametrize("num_layers", [int(os.getenv("M4_RT_LAYERS", "6"))], ids=lambda n: f"L0-{n - 1}")
@pytest.mark.parametrize("n1, n2, chunk", [(3000, 6144, 2048)], ids=["T3000-then-6144-C2048"])
@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(7200)
def test_m4_multiturn_resume(mesh_device, device_params, num_layers, n1, n2, chunk, m4_cfg, m4_golden):
    cfg = m4_cfg
    assert n1 % chunk and n2 % chunk == 0 and n1 < n2
    w = load_weights(cfg, layers=list(range(num_layers)))
    tokens = torch.randint(0, cfg.vocab, (n2,), generator=torch.Generator().manual_seed(87))
    rc = M4RuntimeConfig(
        num_layers=num_layers,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        chunk_size=chunk,
        max_seq_len=-(-n2 // 8192) * 8192,  # bank-aligned slots (see test_m4_runtime)
        num_users=2,
        mesh_shape=tuple(mesh_device.shape),
        num_links=int(os.getenv("M4_NUM_LINKS", "1")),
    )
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    kv = allocate_runtime_caches(mesh_device, cfg, rc)
    rt.compile(kv)
    rows = lambda t: ttnn.to_torch(  # noqa: E731
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_device.shape, dims=(0, 1))
    ).reshape(-1, t.shape[-1])

    def prefill(slot, lo, hi):
        """Chunks [lo, hi) of tokens in slot; the last chunk padded if ragged. Returns the last chunk's L(N-1) out."""
        last = None
        for s in range(lo, hi, chunk):
            e = min(s + chunk, hi)
            ids = tokens[s:e].tolist() + [PAD] * (chunk - (e - s))
            rt.taps = {}
            rt.prefill_chunk(rt.make_chunk_input(ids, s), kv, slot_id=slot, actual_start=s, actual_end=e)
            last = rows(rt.taps[num_layers - 1][1]).bfloat16()
        ttnn.synchronize_device(mesh_device)
        return last

    prefill(0, 0, n1)  # turn 1, ragged
    turn1 = [rt.read_layer_cache(kv, 0, l, n1) for l in range(num_layers)]
    one_pass_out = prefill(1, 0, n2)
    resume = (n1 // chunk) * chunk
    logger.info(f"turn 2 resumes at {resume} (turn 1 ended at {n1})")
    turn2_out = prefill(0, resume, n2)

    bad = []
    for l in range(num_layers):
        lat0, key0 = rt.read_layer_cache(kv, 0, l, n2)
        lat1, key1 = rt.read_layer_cache(kv, 1, l, n2)
        for name, a, b in (("latent", lat0, lat1), ("keys", key0, key1)):
            if not torch.equal(a, b):
                bad.append(f"L{l}.{name} (max |d| {_first_diff(a, b)[0]:.3g}, {_first_diff(a, b)[1]} elems)")
        t_lat, t_key = turn1[l]
        logger.info(
            f"L{l} turn-1 valid rows vs one-pass (reported): latent max|d| {_first_diff(t_lat, lat1[:n1])[0]:.3g}, "
            f"keys max|d| {_first_diff(t_key, key1[: t_key.shape[0]])[0]:.3g}"
        )
    if not torch.equal(turn2_out, one_pass_out):
        bad.append(f"final-chunk L{num_layers - 1} out (max |d| {_first_diff(turn2_out, one_pass_out)[0]:.3g})")
    assert not bad, f"multi-turn resume != one-pass: {bad}"
