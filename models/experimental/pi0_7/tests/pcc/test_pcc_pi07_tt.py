# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pi0.7 on one Blackhole chip vs the PyTorch reference: PCC per stage, then eager and traced latency.

    HF_MODEL=/path/to/gemma-3-4b-it TT_VISIBLE_DEVICES=0 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_tt.py
    # 1x4 mesh: vision one camera per chip, prefix tensor parallel
    PI07_TP=4 TT_VISIBLE_DEVICES=0,1,2,3 pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_tt.py
"""
import os
import statistics
import time

import pytest
import torch
import ttnn

from models.experimental.pi0_7.reference.inputs import example_inputs
from models.experimental.pi0_7.reference.torch_pi07 import (
    Pi07Config,
    Pi07Reference,
    init_pi07_heads,
    load_gemma3_weights,
)
from models.experimental.pi0_7.tt.ttnn_pi07 import TtPi07

CKPT = os.environ.get("HF_MODEL", "/home/user/hf_models/gemma-3-4b-it")


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


TP = int(os.environ.get("PI07_TP", "1"))


@pytest.fixture
def mesh():
    if TP > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    m = ttnn.open_mesh_device(ttnn.MeshShape(1, TP), l1_small_size=24576, trace_region_size=400_000_000)
    yield m
    ttnn.close_mesh_device(m)
    if TP > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def test_pi07_tt(mesh):
    device = mesh
    cfg = Pi07Config()
    weights = {**load_gemma3_weights(CKPT), **init_pi07_heads(cfg)}
    ref = Pi07Reference(cfg, weights)
    images, tokens, mask, state, noise = example_inputs(cfg, CKPT)

    t0 = time.time()
    tt = TtPi07(device, cfg, weights)
    print(f"\nTT model init {time.time() - t0:.0f}s, mesh 1x{TP}")

    def to_torch(t, rows=None):
        x = tt.to_host(t)
        return x if rows is None else x[..., :rows, :]

    inp = tt.prepare_inputs(images, tokens, mask, state, noise)

    # ---- stage PCCs (eager)
    with torch.no_grad():
        emb, pad, ar = ref.embed_prefix(images, tokens, mask, state)
        kvs, _ = ref.prefix_forward(emb, pad, ar)
        masks, pos = ref.suffix_masks(pad)
        ropes = ref._ropes(pos)
        v0 = ref.velocity(noise.float(), torch.ones(1), kvs, masks, ropes)
        want = ref.sample_actions(images, tokens, mask, state, noise)

    results = {}
    tt_emb = tt.embed_prefix(inp)
    if tt.sp:  # sequence-parallel prefix: each chip holds its own rows; stitch them back in chip order
        e = torch.cat([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(tt_emb)], 2)[0, 0, : tt.prefix_len]
    else:
        e = to_torch(tt_emb)[0, 0]
    Ni = tt.num_cams * cfg.tokens_per_image
    results["image tokens"] = pcc(e[:Ni], emb[0, :Ni])
    valid = pad[0]
    results["text+state tokens"] = pcc(e[Ni:][valid[Ni:]], emb[0, Ni:][valid[Ni:]])
    tt_kvs, _ = tt.prefix_forward(tt_emb, inp)
    for i in (0, 5, 16, 33):
        results[f"prefix K layer {i}"] = pcc(to_torch(tt_kvs[i][0])[..., valid, :], kvs[i][0][..., valid, :])
        results[f"prefix V layer {i}"] = pcc(to_torch(tt_kvs[i][1])[..., valid, :], kvs[i][1][..., valid, :])
    tt_v0 = tt.velocity(inp["noise"], 0, tt_kvs, inp)
    results["velocity step 0 (TT KV)"] = pcc(to_torch(tt_v0, 50)[0, 0], v0[0])
    out = tt.forward(inp)
    got = to_torch(out, 50)[0, 0]
    results["actions (5 steps)"] = pcc(got, want[0])
    for k, v in results.items():
        print(f"  {k:28s} PCC {v:.5f}")

    # ---- latency
    def timed(fn, n=10):
        ts = []
        for _ in range(n):
            ttnn.synchronize_device(device)
            t = time.perf_counter()
            fn()
            ttnn.synchronize_device(device)
            ts.append((time.perf_counter() - t) * 1000)
        return statistics.median(ts)

    eager = timed(lambda: tt.forward(inp), n=3)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    traced_out = tt.forward(inp)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    traced = timed(lambda: ttnn.execute_trace(device, tid, cq_id=0, blocking=False))
    trace_pcc = pcc(to_torch(traced_out, 50)[0, 0], want[0])
    ttnn.release_trace(device, tid)
    print(f"  eager {eager:.1f} ms, traced {traced:.1f} ms, traced actions PCC {trace_pcc:.5f}")
    assert results["actions (5 steps)"] > 0.95, results
