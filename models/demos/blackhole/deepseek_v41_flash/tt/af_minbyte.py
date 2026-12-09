# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_AF_MINBYTE=1 (weight upload + call time, default off; meant to be bit-exact, checked on device per T): the attention front
without the replicated wqkv stream.

Today every chip streams all of wqkv (9.75 MB bfp8: bank core b computes y tiles [7b, 7b + 7) from its bank's 1.22 MB). Here chip
column c computes only the 7 tiles bank core c computes today, one tile per bank core (160 K tiles each, 174 KB), and the row exchanges
them:
  stage A  attn_front(mb="A"): bank core t of chip column c computes y tile 7c + t (same K blocking / tile products as today) and
           writes it to the staging rows t * MT + m (tiny 8x32 tiles, 512 B);
  push     tt/idx_push.Push: the 7 * MT staging rows of every chip land in slot c of the landing tensor of all 8 chips of its mesh row
           (one flag increment per page);
  stage B  attn_front(mb=push): bank core b waits for flag b, takes y tiles [7b, 7b + 7) from landing slot b and runs the rest of the
           front (q / kv norm, wq_b) with no wqkv stream.
Landing hazard: two Push instances rotate; a chip can reuse an instance only after every peer has pushed the next call, which they
do after reading this one.
"""
import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import DIM, HEAD_DIM, Q_LORA, _wtype, attn_front
from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import Push

NKT = (Q_LORA + HEAD_DIM) // 32  # 56 wqkv column tiles
PER = 7  # tiles per bank core today = per chip column here


def enabled():
    return os.environ.get("DSV41_AF_MINBYTE", "0") == "1"


def build():
    """upload the stage-A weight copy: DSV41_AF_MINBYTE, or DSV41_AF_MINBYTE_BUILD alone (round A/B: the path is then a call-time switch)"""
    return enabled() or os.environ.get("DSV41_AF_MINBYTE_BUILD", "0") == "1"


def mb_weight(md, w):
    """w [1, 1, DIM, 1792] ([in, out], torch) -> the stage-A copy: on chip column c, bank t (< 7) holds column tile 7c + t (160 K tiles in
    K order), bank 7 zeros. Format as the streamed copies (AF_WDT)."""
    rows, cols = tuple(md.shape)
    # (cols == 1: chip column 0's copy only; single-chip compile / sim checks)
    assert cols in (1, 8) and int(w.shape[-1]) == NKT * 32 and int(w.shape[-2]) == DIM, (
        tuple(md.shape),
        tuple(w.shape),
    )
    w = w.reshape(DIM, NKT * 32).float()
    blocks = []
    for c in range(cols):
        for t in range(8):
            g = PER * c + t
            blocks.append(w[:, g * 32 : (g + 1) * 32] if t < PER else torch.zeros(DIM, 32))
    full = torch.cat(blocks, dim=1).reshape(1, 1, DIM, cols * 8 * 32)
    dram_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(md.dram_grid_size().x - 1, md.dram_grid_size().y - 1))}
    )
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_crs, [DIM, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        full.contiguous(),
        dtype=_wtype(),
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=mem,
        mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(rows, cols)),
    )


_POOL = {}


def _pool(md, MT):
    key = (id(md), MT)
    ent = _POOL.get(key)
    if ent is None:
        n = int(os.environ.get("DSV41_AF_MINBYTE_PUSH_N", "2"))
        assert n >= 2, "one landing instance is not safe (see module doc)"
        staging = ttnn.from_torch(
            torch.zeros(1, 1, PER * MT, 256, dtype=torch.bfloat16),
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        ent = {"st": staging, "p": [Push(md, PER * MT, 512, PER, links=2) for _ in range(n)], "i": 0}
        _POOL[key] = ent
    return ent


def af_minbyte(x, w1mb, w2, gamma, qr, kvn, q, T=None, slot=None, **kw):
    """same outputs as attn_front(x, w1, w2, gamma, qr, kvn, q, stage=3, **kw) with w1mb = mb_weight(w1). ``slot`` (e.g. the layer
    index) picks the landing instance; None rotates. Back-to-back calls with no row collective in between must alternate instances.
    """
    md = x.device()
    T = int(x.shape[-2]) if T is None else T
    MT = 1 if T <= 8 else 2
    ent = _pool(md, MT)
    if slot is None:
        slot = ent["i"]
        ent["i"] += 1
    push = ent["p"][slot % len(ent["p"])]
    kw = dict(kw)
    kw.pop("stage", None)
    ka = dict(kw)
    if os.environ.get("DSV41_AF_MINBYTE_XMCAST", "0") == "1":
        # stage A: x reaches every core by one multicast per column strip (same bytes; the x exchange is on stage A's critical
        # path, which the 4 us weight stream no longer hides)
        ka["x_mcast"] = 1
    attn_front(x, w1mb, w2, gamma, ent["st"], kvn, q, stage=1, T=T, mb="A", **ka)
    push(ent["st"])
    attn_front(x, w1mb, w2, gamma, qr, kvn, q, stage=3, T=T, mb=push, **kw)
    return qr, kvn, q
