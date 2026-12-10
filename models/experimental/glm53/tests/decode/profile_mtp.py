# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Times the MTP head (layer 78, :class:`~models.experimental.glm53.tt.decode.mtp.GLM53MTP`) on one TP8 column, traced,
in its parts and whole:

* ``input``: the vocab-sharded embedding of the predicted token, enorm / hnorm, eh_proj, its all-reduce;
* ``layer``: decoder layer 78 (MLA + its own DSA indexer + MoE);
* ``head``: shared_head.norm, the LM head, the vocab-sharded argmax;
* ``mtp``: all of it (what the last pipeline stage adds to every decode step).

At ``GLM53_PROFILE_POS`` (default ``100,4000``: a dense step and a sparse one, 2048 keys attended). Caches are empty:
timing only. Each trace is replayed ``GLM53_PROFILE_REPLAYS`` (default 200) times back to back; the time per replay is
the wall time over the replays.

    ./python_env/bin/python models/experimental/glm53/tests/decode/profile_mtp.py
"""

from __future__ import annotations

import os
import time

import torch

import ttnn
from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import TL, TPContext, WeightLoader, row_mem
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep
from models.experimental.glm53.tt.decode.model import LM_HEAD_DTYPE, argmax_constants, vocab_sharded_argmax
from models.experimental.glm53.tt.decode.mtp import GLM53MTP

POSITIONS = [int(p) for p in os.environ.get("GLM53_PROFILE_POS", "100,4000").split(",")]
REPLAYS = int(os.environ.get("GLM53_PROFILE_REPLAYS", 200))
MAX_SEQ = int(os.environ.get("GLM53_MAX_SEQ", 4096))
COLUMN = int(os.environ.get("GLM53_PROFILE_COLUMN", 0))


def main():
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.common import row_norm
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4), trace_region_size=128 << 20)
    dev = mesh.create_submesh(ttnn.MeshShape(8, 1), ttnn.MeshCoordinate(0, COLUMN))
    ctx = TPContext(dev)
    model_src = ModelSource(SNAPSHOT)
    t0 = time.perf_counter()
    load = WeightLoader(ctx, PP_CACHE, "model")
    lm_head = load("lm_head", lambda: model_src.lm_head().t(), dtype=LM_HEAD_DTYPE, shard_dim=-1)
    offset, _ = argmax_constants(ctx, lm_head.shape[-1])
    mtp = GLM53MTP(ctx, cfg, LayerSource(cfg.mtp_layer_idx, SNAPSHOT, headers), model_src, PP_CACHE, max_seq=MAX_SEQ)
    used = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9
    print(
        f"LM head {LM_HEAD_DTYPE}; MTP head built in {time.perf_counter() - t0:.0f} s, DRAM {used:.2f} GB / chip (with the LM head)",
        flush=True,
    )

    d = cfg.hidden_size
    gen = torch.Generator().manual_seed(0)
    up_row = lambda: ttnn.from_torch(
        torch.randn(1, 1, 1, d, generator=gen),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=row_mem(ctx, d),
        mesh_mapper=ctx.replicate(),
    )
    h = ttnn.from_torch(
        torch.nn.functional.pad(torch.randn(1, 1, 1, d, generator=gen), (0, 0, 0, 31)),
        dtype=ttnn.bfloat16,
        layout=TL,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    tok = ttnn.from_torch(
        torch.tensor([[[[12345]]]], dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        mesh_mapper=ctx.replicate(),
    )
    x_row = up_row()

    def part_input(step):
        e = row_norm(mtp.embed_row(tok, offset), mtp.enorm, mtp.eps, layout=TL)
        from models.experimental.glm53.tt.common import DRAM, row_all_reduce, to_row

        hn = row_norm(to_row(ctx, h), mtp.hnorm, mtp.eps, layout=TL)
        eh = ctx.local_slice(ttnn.concat([e, hn], dim=3, memory_config=DRAM), dim=3)
        return row_all_reduce(ctx, ttnn.matmul(eh, mtp.eh_proj, compute_kernel_config=ctx.hifi2, memory_config=DRAM))

    def part_layer(step):
        return mtp.layer.forward_row(ttnn.to_memory_config(x_row, row_mem(ctx, d)), None, step)

    def part_head(step):
        x = ttnn.to_memory_config(x_row, row_mem(ctx, d))
        hm = row_norm(x, mtp.head_norm, mtp.eps, layout=TL)
        lg = ttnn.matmul(hm, lm_head, compute_kernel_config=ctx.hifi2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        lg = ttnn.slice(lg, (0, 0, 0, 0), (1, 1, 1, lm_head.shape[-1]))
        return vocab_sharded_argmax(ctx, lg, offset)

    def whole(step):
        return mtp.forward(h, tok, step, lm_head, offset)

    parts = [("input", part_input), ("layer", part_layer), ("head", part_head), ("mtp", whole)]
    results = {}
    for pos in POSITIONS:
        step = DecodeStep.make(ctx, cfg, pos)
        for name, fn in parts:
            fn(step)  # compile
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            fn(step)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            for _ in range(5):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            for _ in range(REPLAYS):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            us = (time.perf_counter() - t0) / REPLAYS * 1e6
            ttnn.release_trace(dev, tid)
            results[(pos, name)] = us
            print(f"pos {pos:5d}  {name:6s} {us:8.1f} us", flush=True)
    draft = ttnn.to_torch(ttnn.get_device_tensors(whole(DecodeStep.make(ctx, cfg, POSITIONS[0])))[0]).item()
    print(f"draft token (random inputs): {draft}", flush=True)
    for pos in POSITIONS:
        r = {n: results[(pos, n)] for n, _ in parts}
        print(
            f"SUMMARY pos {pos}: MTP head {r['mtp']:.1f} us per step = input {r['input']:.1f} + layer 78 "
            f"{r['layer']:.1f} + head {r['head']:.1f} (parts sum {r['input'] + r['layer'] + r['head']:.1f})",
            flush=True,
        )
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
