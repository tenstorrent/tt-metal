# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-profile whole decoder layers per op on one stage: ``forward_row`` (the decode step's residual-row path) of
the layers ``GLM53_PROFILE_LAYER_IDS`` (default ``2,6``: the dense layer 2 and the MoE layer 6, both running their own
indexer) at position ``GLM53_PROFILE_POS`` (default 4095: sparse, 4096 keys scored, index_topk rows attended; with ``GLM53_PROFILE_VERIFY=1`` the MTP verify
step's ``forward_verify`` on two token rows at ``POS - 1, POS``; ``=8`` the block step's eight, ending at ``POS``), on a TP8
column (``GLM53_PROFILE_TP=8``, default) or a TP4 row. Caches are empty: timing only.

Markers as ``profile_decode.py`` (``summarize_decode_profile.py`` reads them): NEG starts a step, ABS a layer, LOG / SIN
bracket the attention and the MLP / MoE bodies.

    TT_METAL_HOME=$PWD ./python_env/bin/python -m tracy -r -v --op-support-count=20000 --dump-device-data-mid-run \\
        --no-web-server models/experimental/glm53/tests/decode/profile_layers.py
    ./python_env/bin/python models/experimental/glm53/tests/decode/summarize_decode_profile.py --show-layers all
    tt-smi -glx_reset
"""

from __future__ import annotations

import os
import time

import torch

import ttnn
from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import TL, TPContext, WeightLoader, row_mem, verify_mem
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep, VerifyStep
from models.experimental.glm53.tt.decode.decoder_layer import GLM53DecoderLayer

TP = int(os.environ.get("GLM53_PROFILE_TP", 8))
LAYER_IDS = [int(i) for i in os.environ.get("GLM53_PROFILE_LAYER_IDS", "2,6").split(",")]
POS = int(os.environ.get("GLM53_PROFILE_POS", 4095))
STEPS = int(os.environ.get("GLM53_PROFILE_STEPS", 4))
MAX_SEQ = int(os.environ.get("GLM53_PROFILE_MAX_SEQ", 8192))
# the verify step: forward_verify on T token rows (1: the MTP step's two; N > 1: N, e.g. 8 for the DFlash2 block step)
_V = int(os.environ.get("GLM53_PROFILE_VERIFY", "0"))
VERIFY_T = 2 if _V == 1 else _V
VERIFY = VERIFY_T > 0


def main():
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource

    cfg = Glm53Config.from_json(SNAPSHOT)
    for k, i in enumerate(LAYER_IDS):  # a shared layer runs with its indexer source, listed before it
        src = cfg.indexer_source(i)
        assert (
            cfg.owns_indexer(i) or src in LAYER_IDS[:k]
        ), f"layer {i} reuses layer {src}'s selection: list {src} first"
    headers = shard_headers(SNAPSHOT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    dev = mesh.create_submesh(ttnn.MeshShape(1, 4) if TP == 4 else ttnn.MeshShape(8, 1), ttnn.MeshCoordinate(0, 0))
    ctx = TPContext(dev)
    built = {}
    for i in LAYER_IDS:
        built[i] = GLM53DecoderLayer(
            ctx,
            cfg,
            i,
            LayerSource(i, SNAPSHOT, headers),
            WeightLoader(ctx, PP_CACHE, f"L{i}"),
            max_seq=MAX_SEQ,
            verify=VERIFY_T or False,
            indexer_source=None if cfg.owns_indexer(i) else built[cfg.indexer_source(i)],
        )
    layers = [built[i] for i in LAYER_IDS]
    print(f"built layers {LAYER_IDS} ({', '.join('MoE' if l.is_moe else 'dense' for l in layers)}) on TP{TP}")
    d = cfg.hidden_size
    if VERIFY:  # rows POS - T + 1 .. POS: the last row sees the same keys as the one-token step at POS
        step = VerifyStep.make(ctx, cfg, POS - VERIFY_T + 1, VERIFY_T)
        x = ttnn.from_torch(
            torch.randn(1, 1, VERIFY_T, d) * 0.1,
            dtype=ttnn.bfloat16,
            layout=TL,
            tile=ttnn.Tile([VERIFY_T, 32]),
            device=dev,
            memory_config=verify_mem(ctx, d, VERIFY_T),
            mesh_mapper=ctx.replicate(),
        )
    else:
        step = DecodeStep.make(ctx, cfg, POS)
        x = ttnn.from_torch(
            torch.randn(1, 1, 1, d) * 0.1,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=row_mem(ctx, d),
            mesh_mapper=ctx.replicate(),
        )
    marker_src = ttnn.to_layout(ctx.upload(torch.zeros(32, 32)), ttnn.TILE_LAYOUT)

    def mark(op):
        ttnn.deallocate(op(marker_src))

    def bracket(fn):  # LOG before a sublayer body, SIN after
        def wrapped(*args, **kwargs):
            mark(ttnn.log)
            out = fn(*args, **kwargs)
            mark(ttnn.sin)
            return out

        return wrapped

    for layer in layers:
        if VERIFY:
            layer.attn.forward_verify = bracket(layer.attn.forward_verify)
            layer.mlp.decode_rows = bracket(layer.mlp.decode_rows)
        else:
            layer.attn.forward = bracket(layer.attn.forward)
            layer.mlp.decode_partial = bracket(layer.mlp.decode_partial)
            if hasattr(layer.mlp, "decode_row"):  # the single-op MoE's
                layer.mlp.decode_row = bracket(layer.mlp.decode_row)

    for _ in range(STEPS):
        mark(ttnn.neg)
        for layer in layers:
            mark(ttnn.abs)
            (layer.forward_verify if VERIFY else layer.forward_row)(x, None, step)
        ttnn.synchronize_device(dev)
    print(
        f"profiled TP{TP} {f'verify T={VERIFY_T}' if VERIFY else 'one-token'} layers {LAYER_IDS}, {STEPS} steps at position {POS}"
    )
    ttnn.ReadDeviceProfiler(dev)
    time.sleep(2)
    os._exit(0)  # closing the mesh with the device profiler on hangs; the data is on disk (mid-run dump)


if __name__ == "__main__":
    main()
