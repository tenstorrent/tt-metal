# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device-profile GLM-5.3's decode step on one ``1 x 4`` stage: the embedding, layers ``0 .. GLM53_PROFILE_LAYERS - 1``
(default 3) and the final norm / LM head / argmax -- the graph ``GLM53TracedDecoder`` traces for a single-stage
pipeline (``_StageTrace.graph``), run eagerly so the ops report attributes device time to each op.

One-tile marker ops split the op stream (none of them occurs in the model): NEG starts a decode step, ABS a layer,
LOG / SIN bracket the attention and MLP bodies, COS starts the LM head. ``summarize_decode_profile.py`` reads them.
Device kernel times are the trace's; the gaps between ops are host dispatch here, not the trace's op-to-op latency.

Run (writes generated/profiler/reports/<stamp>/ops_perf_results_<stamp>.csv), then reset the Galaxy (the mesh is
left open: closing it with the device profiler on hangs)::

    TT_METAL_HOME=$PWD ./python_env/bin/python -m tracy -r -v --op-support-count=20000 --dump-device-data-mid-run \\
        --no-web-server models/experimental/glm53/tests/decode/profile_decode.py
    ./python_env/bin/python models/experimental/glm53/tests/decode/summarize_decode_profile.py
    tt-smi -glx_reset
"""

from __future__ import annotations

import os
import time

import torch

import ttnn
from models.experimental.glm53.tests.helpers import PP_CACHE, SNAPSHOT
from models.experimental.glm53.tt.common import TPContext
from models.experimental.glm53.tt.config import Glm53Config
from models.experimental.glm53.tt.decode.attention import DecodeStep
from models.experimental.glm53.tt.decode.model import PACKET, GLM53DecodeStage, packet

N_LAYERS = int(os.environ.get("GLM53_PROFILE_LAYERS", 3))
POS = int(os.environ.get("GLM53_PROFILE_POS", 128))  # first step's position (> index_topk: sparse selection)
STEPS = int(os.environ.get("GLM53_PROFILE_STEPS", 4))
MAX_SEQ = int(os.environ.get("GLM53_PROFILE_MAX_SEQ", 4096))
TP = int(os.environ.get("GLM53_PROFILE_TP", 4))  # 4: a 1 x 4 row stage, 8: an 8 x 1 column stage


def main():
    from models.experimental.glm53.reference.checkpoint import shard_headers
    from models.experimental.glm53.tt.weights import LayerSource, ModelSource

    cfg = Glm53Config.from_json(SNAPSHOT)
    headers = shard_headers(SNAPSHOT)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(8, 4))
    dev = mesh.create_submesh(ttnn.MeshShape(*((1, 4) if TP == 4 else (8, 1))), ttnn.MeshCoordinate(0, 0))
    ctx = TPContext(dev)
    st = GLM53DecodeStage(
        ctx,
        cfg,
        list(range(N_LAYERS)),
        lambda i: LayerSource(i, SNAPSHOT, headers),
        ModelSource(SNAPSHOT),
        PP_CACHE,
        max_seq=MAX_SEQ,
        first=True,
        last=True,
    )
    print(f"built layers 0..{N_LAYERS - 1} ({', '.join('MoE' if l.is_moe else 'MLP' for l in st.layers)})")

    l1 = lambda t, dtype: ttnn.from_torch(
        t,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    zeros = l1(torch.zeros(1, 1, 1, PACKET - 2), ttnn.int32)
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

    for layer in st.layers:
        layer.attn.forward = bracket(layer.attn.forward)
        layer.mlp.decode_partial = bracket(layer.mlp.decode_partial)

    tok = 9906  # any token id
    for k in range(STEPS):
        mark(ttnn.neg)
        pkt = l1(packet(tok, POS + k), ttnn.int32)
        x = st.embed_token(pkt)
        step = DecodeStep.from_packet(cfg, pkt, st.tables)
        pending = None
        for layer in st.layers:
            mark(ttnn.abs)
            x, pending = layer.forward_row(x, pending, step)
        mark(ttnn.cos)
        nxt = st.next_packet(x, pending, pkt, zeros)
        tok = int(ttnn.to_torch(nxt, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))[0, 0, 0, 0])
        ttnn.synchronize_device(dev)
    print(f"profiled {STEPS} steps at positions {POS} .. {POS + STEPS - 1}")
    ttnn.ReadDeviceProfiler(dev)
    time.sleep(2)
    os._exit(0)  # closing the mesh with the device profiler on hangs; the data is on disk (mid-run dump)


if __name__ == "__main__":
    main()
