# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The 16-row verify (DFLASH_B1_LOOK16: [8, 32] row halves in kernels/stream_{gate_up,down}_union_writer.cpp,
ROW_HALVES) against the 8-row verify on rows 0-7, on the GPTQ-rounded transposed expert layers of the release settings
(W_TRANSPOSED: each output column's bias is two residual terms at K = 0 and 16, fused_decode/mxfp4_split.py
bias_tiles_t). Real weights, a book prompt; both passes run the release settings' transposed layers only, renumbered as
a shorter model (the exact top-1 split layers, UNION_SPLIT, do not build at 16 rows: the router's union_ids_exact holds
at most 32 union entries, kernels/router_topk.hpp).

Compared: the hidden state after the first layer (attention + MoE + residual; the drafter context capture of rows 0-7,
the same buffer for both passes). The 8-row pass reruns bit-exactly. Measured on the P300X2 (#69609 head, 2026-12-16):
with the halves' bias tiles holding only the K = 0 term (the bug: the second residual term of every gate|up and down
bias dropped) mean |diff| 0.00465, max 1.84 (|h| <= 49); with both terms 0.00108, max 0.5. The rest is not from the
bias: the 16-row pass is not bit-exact to the 8-row one (logged LM-head keys over all transposed layers: 7 of 8 argmaxes
agree after the fix, 6 before).

    pytest models/demos/gpt_oss/tests/test_look16_rows.py -s
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss.demo.dflash_demo import book_prompt, build_dflash, fetch_books, parametrize_dflash_mesh

ISL = 2000
MEAN_TOL, MAX_TOL = 0.0025, 1.0  # (measured 0.00108 / 0.5 fixed, 0.00465 / 1.84 without the K = 16 bias term)


def _only_layers(v, keep):
    """FusedVerify v over the layers `keep` only (in order, renumbered 0 ..): each keeps its own weights, norms, K / V
    cache and expert layout; the drafter context capture of the first one's output."""
    v.layers = [v.layers[i] for i in keep]
    v.kv_cache = [v.kv_cache[i] for i in keep]
    v.gamma_in = [v.gamma_in[i] for i in keep]
    v.gamma_post = [v.gamma_post[i] for i in keep]
    for name in ("down_bal", "w_transposed", "w_split"):
        d = getattr(v, name)
        setattr(v, name, {j: d[i] for j, i in enumerate(keep)})
    v.capture_layers = [0]


@pytest.mark.timeout(3600)
@parametrize_dflash_mesh()
def test_look16_rows(mesh_device, device_params, monkeypatch):
    monkeypatch.setenv("DFLASH_B1_LOOK16", "1")
    fetch_books(ISL + 64)
    runner, tokenizer = build_dflash(mesh_device, 16384)
    v8, v16 = runner.verify, runner.verify16
    assert v16 is not None
    keep = [i for i in range(len(v8.layers)) if v8.w_transposed[i] and not v8.w_split[i]]
    assert len(keep) >= 2, (v8.w_transposed, v8.w_split)
    ids = book_prompt(tokenizer, ISL)
    first = runner.prefill(ids)
    s = len(ids)
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    for v in (v8, v16):
        _only_layers(v, keep[:2])
    ctx = runner.fused.ctx_buf  # (rows 0-7 of both passes: the 16-row pass's first context half)

    def run(v, block):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([block], dtype=torch.int32), dtype=ttnn.uint32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), v.tokens)  # fmt: skip
        v.set_positions(s)
        v.forward()
        if v is v16:  # (the shared partial's 8-row pad bytes: zero again for the 8-row passes)
            runner._zero_partial(device=True)
            runner._zero_partial()
        ttnn.synchronize_device(mesh_device)
        return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(ctx)]

    blk = [first] + ids[100:115]
    h8 = run(v8, blk[:8])
    h16 = run(v16, blk)
    h8b = run(v8, blk[:8])
    rerun = max(float((a - b).abs().max()) for a, b in zip(h8, h8b))
    diff_max = max(float((a - b).abs().max()) for a, b in zip(h8, h16))
    diff_mean = sum(float((a - b).abs().mean()) for a, b in zip(h8, h16)) / len(h8)
    h_max = max(float(a.abs().max()) for a in h8)
    logger.info(
        f"LOOK16_ROWS layer-0 output rows 0-7, 16-row vs 8-row: mean |diff| {diff_mean:.5g}, max {diff_max:.4g} "
        f"(8-row rerun max {rerun}; max |h| {h_max:.4g})"
    )
    assert rerun == 0.0
    assert diff_mean <= MEAN_TOL and diff_max <= MAX_TOL, (diff_mean, diff_max)
