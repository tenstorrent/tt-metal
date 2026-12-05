# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-EMBHEAD: device-program counts (ttnn graph capture, ONE chip via chips.sh) of the embedding path, the final mixer + head + tail
chain and the PLE step. Counts ttnn::prim:: / DeviceOperation nodes after a warm call and prints the name histogram."""

import collections
import json
import sys

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import load_hc_weights, make_residual, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn import embedding_head as eh
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import greedy_tail as gt
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

OUT = sys.argv[1]
dev = open_dev(32)
fo = open(OUT, "a")


def count(name, fn):
    out = fn()  # warm
    ttnn.synchronize_device(dev)
    for t in out if isinstance(out, (tuple, list)) else (out,):
        ttnn.deallocate(t)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    cap = ttnn.graph.end_graph_capture()
    names = [n["params"].get("name", "") for n in cap if n.get("node_type") == "function_start"]
    prim = [
        x
        for x in names
        if x.startswith("ttnn::prim::") or "DeviceOperation" in x or x.startswith("tt::tt_metal::operation")
    ]
    rec = dict(piece=name, n_device_ops=len(prim), hist=dict(collections.Counter(prim)))
    print(json.dumps(rec), flush=True)
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    for t in out if isinstance(out, (tuple, list)) else (out,):
        ttnn.deallocate(t)


ck = Qwen4Checkpoint(SNAPSHOT)
emb = eh.TokenEmbedding(dev, eh.embedding_table(ck))
row = ttnn.from_torch(
    torch.arange(32).float().reshape(1, 1, 1, 32), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev
)
ids4 = emb.alloc_ids(4)
count("embedding_ids4", lambda: emb.residual(ids4))
count("embedding_from_token_row", lambda: emb.from_token_row(row))
head = eh.FinalHead(dev, load_hc_weights(0, "mixer"), eh.lm_head_shard(ck, 2), mixer_opts=eh.MIXER_P1)
R = ttnn.from_torch(
    make_residual(1).reshape(1, 4, 32, 2048),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=head.mixer.r_mc,
)
count("mixer_p1", lambda: head.hidden(R))
h = head.hidden(R)
count("lm_head_linear (+act shard)", lambda: head.head(h))
lg = head.head(h)
count("tail_transposed", lambda: gt.greedy_candidates_transposed(lg))
count("tail_composed_stock", lambda: gt.greedy_candidates_composed(ttnn.to_memory_config(lg, ttnn.DRAM_MEMORY_CONFIG)))


def chain():
    logits = head.logits(R)
    packed = gt.greedy_candidates_transposed(logits)
    ttnn.deallocate(logits)
    return packed


count("head_chain_mixer_head_tail", chain)
ttnn.close_mesh_device(dev)
