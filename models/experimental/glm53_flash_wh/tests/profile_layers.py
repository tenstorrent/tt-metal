# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-profile the first pipeline stage's layers (0 .. GLM_PP_PROFILE_LAYERS - 1, default 6 = layers 0-5: KDA +
dense MLP x3, MLA/DSA + MoE, KDA + MoE x2) on one 1 x 4 stage: one prefill chunk and a few decode steps.

The inputs are the real embedded tokens of a prompt (so the MoE routing, and with it the expert sparsity, is
realistic) carried through the layers. One-tile marker ops delimit phases, layers and sublayer bodies so
``summarize_profile.py`` can attribute device time. The decode steps run the traced-decode graph
(``DecoderLayer.decode_step`` against fixed ``max_seq`` caches) eagerly: same device kernels as the trace replay, but
host dispatch gaps in between, so read device kernel time, not op-to-op latency.

Run (writes generated/profiler/reports/<stamp>/ops_perf_results_<stamp>.csv)::

    PYTHONPATH=$PWD:$PWD/models/experimental/glm53_flash/reference TT_METAL_HOME=$PWD \\
      ./python_env/bin/python -m tracy -r -v --op-support-count=20000 --dump-device-data-mid-run --no-web-server \\
      models/experimental/glm53_flash/tests/pipeline_parallel_prefill/profile_layers.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch

import ttnn

from checkpoint import default_snapshot_dir, load_embedding, shard_headers
from models.experimental.glm53_flash_wh.tt.config import Glm5NextTextConfig
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.common import (
    ChunkInfo,
    DecodeInfo,
    TPContext,
    VerifyInfo,
)
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.decode_mhc import pack_streams, pack_streams_n
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.decoder_layer import DecoderLayer
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.model import DECODE_ROWS, streams_from_host
from models.experimental.glm53_flash_wh.tt.pipeline_parallel_prefill.weights import LayerSource

N_LAYERS = int(os.environ.get("GLM_PP_PROFILE_LAYERS", "6"))
CHUNK = int(os.environ.get("GLM_PP_PROFILE_CHUNK", "2048"))
DECODE_STEPS = int(os.environ.get("GLM_PP_PROFILE_DECODE_STEPS", "3"))
MAX_SEQ = int(os.environ.get("GLM_PP_PROFILE_MAX_SEQ", "4096"))  # sparse-DSA step cost scales with it
CACHE = Path(os.environ.get("GLM_PP_CACHE", Path.home() / ".cache/ttnn/models/glm53_flash_pp"))
PROMPT = "Explain, step by step and with worked examples, how a transformer language model generates text. " * 40


def main():
    snap = default_snapshot_dir()
    cfg = Glm5NextTextConfig.from_json(str(snap))
    from models.experimental.glm53_flash_wh.tt.tokenizer_chat import load_tokenizer

    ids = load_tokenizer(snap).encode_chat([{"role": "user", "content": PROMPT}])
    while len(ids) < CHUNK + 2 * DECODE_STEPS + 2:
        ids = ids + ids
    ids = torch.tensor(ids[: CHUNK + 2 * DECODE_STEPS + 2])
    emb = load_embedding(snap, shard_headers(snap))[ids].to(torch.bfloat16)  # [S, D]
    x_host = emb[:, None, :].expand(-1, cfg.hc_mult, -1).reshape(ids.numel(), -1)  # [S, hc * D]

    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    stage = mesh.create_submesh(ttnn.MeshShape(1, 4), ttnn.MeshCoordinate(0, 0))
    ctx = TPContext(stage)
    layers = [DecoderLayer(ctx, cfg, i, LayerSource(i, snap), cache_dir=CACHE) for i in range(N_LAYERS)]
    print(
        f"built layers 0..{N_LAYERS - 1}: "
        + ", ".join(f"L{l.idx} {'KDA' if l.is_kda else 'MLA'}+{'MoE' if l.is_moe else 'MLP'}" for l in layers)
    )

    marker_src = ctx.zeros_rm(32, 32, ttnn.bfloat16)
    marker_src = ttnn.to_layout(marker_src, ttnn.TILE_LAYOUT)

    def mark(op):
        # tracy signposts are not captured in this setup; ABS / NEG / LOG / SIN never occur in the model, so these
        # one-tile ops delimit phases (NEG), layers (ABS) and each sublayer's body (LOG before, SIN after)
        ttnn.deallocate(op(marker_src))

    sublayer = DecoderLayer._sublayer

    def marked_sublayer(self, streams_rm, hcon, norm, body):
        def marked_body(h):
            mark(ttnn.log)
            y = body(h)
            mark(ttnn.sin)
            return y

        return sublayer(self, streams_rm, hcon, norm, marked_body)

    DecoderLayer._sublayer = marked_sublayer
    sublayer_packed = DecoderLayer._sublayer_packed

    def marked_sublayer_packed(self, xp, hcon, norm, body):
        def marked_body(h):
            mark(ttnn.log)
            y = body(h)
            mark(ttnn.sin)
            return y

        return sublayer_packed(self, xp, hcon, norm, marked_body)

    DecoderLayer._sublayer_packed = marked_sublayer_packed
    decode_sublayer = DecoderLayer._decode_sublayer

    def marked_decode_sublayer(self, packed, hcon, norm, body):
        def marked_body(h):
            mark(ttnn.log)
            y = body(h)
            mark(ttnn.sin)
            return y

        return decode_sublayer(self, packed, hcon, norm, marked_body)

    DecoderLayer._decode_sublayer = marked_decode_sublayer

    def prefill():
        mark(ttnn.neg)
        info = ChunkInfo(ctx, 0, CHUNK, CHUNK, cfg.index_kpool)
        s = streams_from_host(ctx, x_host[:CHUNK], CHUNK)
        states = []
        for layer in layers:
            mark(ttnn.abs)
            s, st = layer.forward(s, layer.new_state(), info)
            states.append(st)
        ttnn.synchronize_device(stage)
        return states

    def verify(states, steps):
        """The speculative verify step (two tokens a step, ``DecoderLayer.verify_step``)."""
        caches = [layer.spec_cache(st, MAX_SEQ, 2) for layer, st in zip(layers, states)]
        info = VerifyInfo(ctx, MAX_SEQ, 2, cfg.index_kpool)
        if os.environ.get("GLM_PP_PROFILE_SPARSE") == "1":
            info.sparse = True
            for layer, cache in zip(layers, caches):
                layer.enter_sparse(cache)
        for k in range(steps):
            pos = CHUNK + 2 * k
            mark(ttnn.neg)
            pkt = VerifyInfo.packet([int(ids[pos]), int(ids[pos + 1])], pos, 1, cfg.index_kpool)
            info.build(ctx.upload(pkt, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT))
            rows = streams_from_host(ctx, x_host[pos : pos + 2], 2)
            s = pack_streams_n(ctx, rows, cfg.hc_mult, cfg.hidden_size, 2)
            for layer, cache in zip(layers, caches):
                mark(ttnn.abs)
                s = layer.verify_step(s, cache, info)
            ttnn.synchronize_device(stage)

    def decode(states, steps):
        if os.environ.get("GLM_PP_PROFILE_VERIFY") == "1":
            return verify(states, steps)
        caches = [layer.decode_cache(st, MAX_SEQ) for layer, st in zip(layers, states)]
        info = DecodeInfo(ctx, MAX_SEQ, cfg.index_kpool, DECODE_ROWS)
        if os.environ.get("GLM_PP_PROFILE_SPARSE") == "1":  # profile the sparse-DSA step form
            info.sparse = True
            for layer, cache in zip(layers, caches):
                layer.enter_sparse(cache)
        for k in range(steps):
            pos = CHUNK + k
            mark(ttnn.neg)
            info.build(ctx.upload(DecodeInfo.packet(int(ids[pos]), pos), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT))
            s = pack_streams(ctx, streams_from_host(ctx, x_host[pos : pos + 1], 1), cfg.hc_mult, cfg.hidden_size)
            for layer, cache in zip(layers, caches):
                mark(ttnn.abs)
                s = layer.decode_step(s, cache, info)
            ttnn.synchronize_device(stage)

    # no warm-up: program compilation is host time and does not show in the device kernel durations. Only the first
    # mid-run dump makes it into the ops report, so read once, at the end.
    decode(prefill(), DECODE_STEPS)
    ttnn.ReadDeviceProfiler(stage)
    # closing the 8 x 4 mesh with the device profiler on hangs in the final profiler read; the data is already on disk
    # (--dump-device-data-mid-run), so give tracy a moment to stream the host zones and exit without closing
    time.sleep(2)
    os._exit(0)


if __name__ == "__main__":
    main()
