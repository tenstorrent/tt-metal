# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-MOEBLOCK plan evidence (NOT a deliverable kernel): main's sibling ``qwen38_flash_next/ttnn/fused/router_tail`` generic_op
kernel, unmodified, as a timing PROXY for a fused Qwen4 router tail.  It is built for 512 experts / top-10, so the 256 Qwen4 logits
are padded with -30000 (never selected, exp = 0) and top_k = 8 is passed; it writes straight into the moe_compute drain-core shards.
  chips.sh run b2-moeblock -- env PYTHONPATH=<worktree> python proxy_router_tail.py <out.jsonl>"""

import json
import os
import sys

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail as rt

out = open(sys.argv[1], "a")
dev = open_dev(96)
torch.manual_seed(0)
E = 256
for dt_name, dt in (("fp32", ttnn.float32), ("bf16", ttnn.bfloat16)):
    logits = (torch.randn(32, E) * 2).bfloat16()
    full = torch.cat([logits, torch.full((32, 512 - E), -30000.0).bfloat16()], dim=1).reshape(1, 1, 32, 512)
    lt = ttnn.from_torch(
        full.float() if dt == ttnn.float32 else full,
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    rt.router_tail_prepare(dev)
    drain = ttnn.experimental.get_moe_tilize_drain_core(dev, 8, 4, 2048)
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}), [32, 8], ttnn.ShardOrientation.ROW_MAJOR),
    )
    sc = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 8]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    ix = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 8]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    rt.router_tail_into(lt, sc, ix, top_k=8)
    ttnn.synchronize_device(dev)
    gi = ttnn.to_torch(ix).reshape(32, 8).long()
    gs = ttnn.to_torch(sc).reshape(32, 8).float()
    rv, ri = torch.topk(torch.softmax(logits.float(), -1), 8, -1)
    rv = rv / rv.sum(-1, keepdim=True)
    same = sum(set(a.tolist()) == set(b.tolist()) for a, b in zip(gi, ri))
    t = trace_time(dev, lambda: (rt.router_tail_into(lt, sc, ix, top_k=8), None)[1])
    rec = dict(
        what="sibling router_tail as is (E=512 padded, k=8) into the drain shards",
        logits_dtype=dt_name,
        chips=os.environ.get("TT_VISIBLE_DEVICES"),
        ids_set_equal_tokens=same,
        scores_maxabs_vs_oracle_sorted=float((gs.sort(-1)[0] - rv.sort(-1)[0]).abs().max()),
        **t,
    )
    print(json.dumps(rec), flush=True)
    out.write(json.dumps(rec) + "\n")
    out.flush()
ttnn.close_mesh_device(dev)
