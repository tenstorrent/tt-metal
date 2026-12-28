# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Several conversations in one stage's caches (``attention.CacheSlots``) on a TP8 stage.

* ``test_of_packet``: a step's cache row and page table, built on device from its packet.
* ``test_slot_matches_a_cache_of_its_own``: the attention of a ``full`` and a ``shared`` layer in a slot among others,
  bit for bit that of a cache holding only this conversation, and it leaves the other slots' rows alone.

pytest models/experimental/glm53/tests/decode/test_cache_slots.py
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tests.helpers import CHECKPOINT_SKIP, PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import DRAM, RM, TL, TPContext, WeightLoader
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import (
    KV_BLOCK,
    CacheSlots,
    DecodeStep,
    GLM53MLADecode,
    VerifyStep,
    token_tile,
)

FULL_LAYER, SHARED_LAYER = 2, 3
MAX_SEQ, SLOTS = 4096, 3


def _packet(ctx, pos: int, slot: int) -> ttnn.Tensor:
    pkt = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
    pkt[..., 1], pkt[..., CacheSlots.PACKET_SLOT] = pos, slot
    return ctx.upload(pkt, ttnn.int32, RM)


@pytest.mark.parametrize("max_seq, slots", [(4096, 4), (32768, 4)])
def test_of_packet(column, max_seq, slots) -> None:
    ctx = TPContext(column)
    cs = CacheSlots(ctx, max_seq, slots)
    blocks = max_seq // KV_BLOCK
    for slot in range(slots):
        for pos in (0, KV_BLOCK - 1, max_seq - 1):
            pos_f = ctx.upload(torch.full((1, 1, 1, 1), float(pos)), ttnn.float32, TL)
            row, table = cs.of_packet(_packet(ctx, pos, slot), pos_f)
            assert (row.dtype, table.dtype) == (ttnn.int32, ttnn.int32)
            assert tuple(row.shape) == (1,) and tuple(table.shape) == (1, slots * blocks)
            assert ctx.download(row).tolist() == [slot * max_seq + pos]
            table = ctx.download(table)[0]
            assert table[:blocks].tolist() == list(range(slot * blocks, (slot + 1) * blocks))
            assert 0 <= int(table.min()) and int(table.max()) < slots * blocks


def _fill(ctx, module, slots: int, at: int) -> None:
    """The conversation's (random) rows in slot ``at``; other conversations' in the other slots."""
    kv_w, di = module.kv_cache.shape[-1], module.cfg.index_head_dim
    draw = lambda w, seed: torch.randn(MAX_SEQ, w, generator=torch.Generator().manual_seed(seed))
    fill = lambda w, base: torch.cat([draw(w, base + (0 if s == at else 1 + s)) for s in range(slots)])
    rows = slots * MAX_SEQ
    module.kv_cache = ctx.upload(fill(kv_w, 100).reshape(1, 1, rows, kv_w), ttnn.bfloat16, RM)
    module.kv_pool = ttnn.reshape(module.kv_cache, (rows // KV_BLOCK, 1, KV_BLOCK, kv_w))
    if module.own_indexer:
        module.idx_state.key_cache = ctx.upload(fill(di, 200).reshape(rows // KV_BLOCK, 1, KV_BLOCK, di))


@CHECKPOINT_SKIP
@pytest.mark.parametrize("T", [1, 2, 8], ids=["t1", "t2", "t8"])
def test_slot_matches_a_cache_of_its_own(column, T) -> None:
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    ctx = TPContext(column)
    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    tables = DecodeStep.rope_tables(ctx, cfg, MAX_SEQ)
    layers = (FULL_LAYER, SHARED_LAYER)
    # dense, across a cache block's boundary, across the top-k, and sparse
    positions = [5, KV_BLOCK - 1, cfg.index_topk - 1, 3 * KV_BLOCK + cfg.index_topk - 1, 4000]
    xs = {i: torch.randn(T, cfg.hidden_size, generator=torch.Generator().manual_seed(i)) for i in layers}
    outs, caches = {}, {}
    for slots, at in ((1, 0), (SLOTS, 1), (SLOTS, SLOTS - 1)):
        full = None
        modules = {}
        for i in layers:
            modules[i] = GLM53MLADecode(
                ctx,
                cfg,
                LayerSource(i, SNAPSHOT, headers),
                WeightLoader(ctx, PP_CACHE, f"L{i}"),
                max_seq=MAX_SEQ,
                indexer_source=full,
                verify=T if T > 1 else False,
                slots=slots,
            )
            full = full or modules[i]
            _fill(ctx, modules[i], slots, at)
        before = {i: ctx.download(m.kv_cache)[0, 0] for i, m in modules.items()}
        cache_slots = CacheSlots(ctx, MAX_SEQ, slots) if slots > 1 else None
        got = []
        for pos in positions:
            pkt = _packet(ctx, pos, at)
            if T == 1:
                step = DecodeStep.from_packet(cfg, pkt, tables, cache_slots)
            else:
                step = VerifyStep.from_packet(cfg, pkt, tables, tokens=T, slots=cache_slots)
            for i, m in modules.items():
                if T == 1:
                    x = torch.zeros(1, 1, 32, cfg.hidden_size)
                    x[0, 0, 0] = xs[i][0]
                    out = m.forward(ctx.upload(x), step)
                else:
                    x = ttnn.from_torch(
                        xs[i].reshape(1, 1, T, -1),
                        dtype=ttnn.bfloat16,
                        layout=TL,
                        tile=token_tile(T),
                        device=ctx.device,
                        memory_config=DRAM,
                        mesh_mapper=ctx.replicate(),
                    )
                    out = m.forward_verify(x, step)
                got.append(ctx.download(out).float().reshape(-1, out.shape[-1])[:T])
        outs[slots, at] = got
        written = [p + t for p in positions for t in range(T)]
        for i, m in modules.items():
            after = ctx.download(m.kv_cache)[0, 0]
            caches[slots, at, i] = after[at * MAX_SEQ : (at + 1) * MAX_SEQ]
            changed = (after != before[i]).any(dim=-1).nonzero().flatten().tolist()
            assert changed == [at * MAX_SEQ + p for p in written], f"layer {i}: rows {changed} changed"
    alone = (1, 0)
    for key in outs:
        for n, (g, w) in enumerate(zip(outs[key], outs[alone])):
            assert torch.equal(g, w), f"{key}: position {positions[n // 2]} layer {layers[n % 2]} differs"
        for i in layers:
            assert torch.equal(caches[(*key, i)], caches[(*alone, i)]), f"{key}: layer {i}'s cache differs"
