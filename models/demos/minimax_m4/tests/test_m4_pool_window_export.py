# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M4 prefill: the open index-group window (config "02", ALIAS 02) written in-layer on device.

One L0 stage, C 5120, 3 slots, PREFILL_M4_MIGRATE_POOL_STATE=1. Chunks ending at end with (end - 1) % 4 = 0..3 (k
of a len = end hand-off), at an aligned and at a rotated (128-aligned) start, written into slot 1. Per chunk: the
page (layer 0, slot 1) of pool_window on SP chip 0 == pack_pool_window(fp32 raw keys of positions 4g .. end-2 from
the tapped device raw) + the row-3 stamp v2 byte for byte (fp32 -> bf16 rounding mode reported if it differs), rows
>= k zero; slots 0/2 unchanged since after compile() (its warm-up chunks write slot 0). Every SP chip's replica is
checked equal to chip 0's. On a mismatch: differing words, max ulp, and the pre-permute window (pool_tap) vs the host
rows, to tell selection/rounding from the permute / slot write.
First silicon run 2026-12-16 (c09u08): k = 0 exact; k > 0 off (fp32 select through tf32, fixed: select in BF16);
"other slots" was the compile warm-up's slot 0.
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.minimax_m4.reference.weights_source import load_weights
from models.demos.minimax_m4.tests.m4_device_params import RING_8X1
from models.demos.minimax_m4.tt.runners import kv_chunk_table as kt
from models.demos.minimax_m4.tt.runtime import M4RuntimeConfig, TtM4PrefillRuntime, allocate_runtime_caches

C, MAX_SEQ, USERS, SLOT = 5120, 40960, 3, 1
# (start, end): k = (end - 1) % 4 = 1, 2, 3, 0 at start 0; then a rotated start (5120 + 7*128) with k = 2
CASES = [(0, 1002), (0, 1003), (0, 4100), (0, 1001), (5120 + 896, 5120 + 896 + 3003)]


@RING_8X1
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(3600)
def test_m4_pool_window_export(mesh_device, device_params, m4_cfg, monkeypatch):
    monkeypatch.setenv("PREFILL_M4_MIGRATE_POOL_STATE", "1")
    cfg, sp = m4_cfg, mesh_device.shape[0]
    w = load_weights(cfg, layers=[0])
    tokens = torch.randint(0, cfg.vocab, (MAX_SEQ,), generator=torch.Generator().manual_seed(90))
    rc = M4RuntimeConfig(num_layers=1, first_layer_idx=0, is_first_rank=True, is_last_rank=True, chunk_size=C,
                         max_seq_len=MAX_SEQ, num_users=USERS, mesh_shape=tuple(mesh_device.shape),
                         num_links=int(os.getenv("M4_NUM_LINKS", "1")))
    rt = TtM4PrefillRuntime(mesh_device, cfg, w, rc, weight_cache_path=os.getenv("M4_WEIGHT_CACHE"))
    kv = allocate_runtime_caches(mesh_device, cfg, rc)
    assert kv.pool_window is not None
    rt.compile(kv)
    ttnn.synchronize_device(mesh_device)
    base = ttnn.to_torch(ttnn.get_device_tensors(kv.pool_window)[0]).reshape(USERS, -1).clone()
    logger.info(f"after compile: slot pages non-zero {[bool(base[u].any()) for u in range(USERS)]}")
    attn = rt.layers[0].attn
    bad = []
    for start, end in CASES:
        ids = tokens[start:end].tolist() + [0] * (start + C - end)
        attn.raw_tap, attn.pool_tap = [], []
        rt.prefill_chunk(rt.make_chunk_input(rotate_chunk_tokens(ids, start, sp), start), kv, slot_id=SLOT,
                         actual_start=start, actual_end=end)
        ttnn.synchronize_device(mesh_device)
        raw = torch.stack([ttnn.to_torch(t).float().reshape(-1, cfg.idx_dim) for t in
                           ttnn.get_device_tensors(attn.raw_tap[0])])  # [sp, cl, 128]
        # RNE check (t4 12-16): the device fp32 -> bf16 typecast of ALL raw keys of the chunk vs torch's bf16 cast
        # (RNE), bit for bit; also counted against truncation to name the mode if it is not RNE.
        dev_b = torch.stack([ttnn.to_torch(t).reshape(-1, cfg.idx_dim) for t in
                             ttnn.get_device_tensors(attn.pool_tap[0])]).view(torch.int16)  # [sp, cl, 128]
        rne = raw.bfloat16().view(torch.int16)
        trn = (raw.view(torch.int32) >> 16).to(torch.int16)
        n_rne, n_trn = int((dev_b != rne).sum()), int((dev_b != trn).sum())
        ties = int((raw.view(torch.int32) & 0xFFFF != 0x8000).logical_not().sum())
        logger.info(f"[{start},{end}) RNE_CHECK device typecast vs torch bf16 (RNE): {n_rne}/{rne.numel()} differ; "
                    f"vs truncation: {n_trn} differ; exact-tie inputs: {ties}")
        if n_rne:
            bad.append(f"[{start},{end}) device typecast not RNE ({n_rne} differ)")
        tap = torch.stack([ttnn.to_torch(t).reshape(-1)[: 4 * cfg.idx_dim] for t in
                           ttnn.get_device_tensors(attn.pool_tap[1])])  # [sp, 512] row-major [4,128], bf16
        attn.raw_tap = attn.pool_tap = None
        pos = attn.chunk_positions(start, C)  # [sp, cl]
        first, k = kt.open_group(end - 1)
        rows = [raw[(pos == p).nonzero()[0][0], (pos == p).nonzero()[0][1]] for p in range(first, first + k)]
        stamp = kt.stamp_window(end - 1, 0)  # v2 stamp in row 3 (layer 0 of this one-layer stage)
        want = (kt.pack_pool_window(torch.stack(rows) if rows else torch.zeros(0, cfg.idx_dim)).float()
                + stamp.float()).bfloat16()
        reps = [ttnn.to_torch(t).reshape(USERS, -1) for t in ttnn.get_device_tensors(kv.pool_window)]
        got = reps[0][SLOT]
        exact = torch.equal(got.view(torch.int16), want.view(torch.int16))
        trunc = kt.pack_pool_window(torch.zeros(0, cfg.idx_dim))
        if rows:  # the same rows truncated instead of RNE, to name the rounding mode on a mismatch
            t = torch.stack(rows).view(torch.int32) & ~0xFFFF
            trunc = kt.pack_pool_window(t.view(torch.float32))
        trunc = (trunc.float() + stamp.float()).bfloat16()
        others_ok = torch.equal(reps[0][[0, 2]].view(torch.int16), base[[0, 2]].view(torch.int16))
        logger.info(f"[{start},{end}) k={k} group@{first}: byte-exact {exact}; "
                    f"matches truncation {torch.equal(got.view(torch.int16), trunc.view(torch.int16))}; "
                    f"slots 0/2 unchanged {others_ok}; replicas equal "
                    f"{all(torch.equal(r, reps[0]) for r in reps)}")
        if not exact:
            d = (got.view(torch.int16).int() - want.view(torch.int16).int()).abs()
            host_rows = torch.zeros(4, cfg.idx_dim)
            if rows:
                host_rows[:k] = torch.stack(rows)
            hr = host_rows.bfloat16().view(torch.int16).int()
            gu = kt.unpack_pool_window(got).view(torch.int16)
            wu = kt.unpack_pool_window(want).view(torch.int16)
            td = [int((t.view(torch.int16).int().reshape(4, -1) - hr).abs().max()) for t in tap]
            logger.info(f"  mismatch: {int((d > 0).sum())}/512 words differ, max ulp {int(d.max())}; "
                        f"rows differing {[r for r in range(4) if not torch.equal(gu[r], wu[r])]}"
                        f"; pre-permute tap max ulp vs host RNE rows per chip {td}")
            bad.append(f"[{start},{end}) window")
        if not others_ok:
            bad.append(f"[{start},{end}) slots 0/2 changed")
        if not all(torch.equal(r, reps[0]) for r in reps):
            bad.append(f"[{start},{end}) replicas differ")
    assert not bad, bad
