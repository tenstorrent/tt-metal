# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip, stock ops only: what the chip-local back half of a sliced MoE layer costs with ops that exist
(goal50/SHARED_EXPERTS.md step 2): untilize of the gathered x and of the routed op's bf8 output, the row-indexed
post_combine_reduce, and the two reshapes between one-page and per-token index tensors. Wall time, launch to
synchronize, program cache warm. Log lines start with HY4_G50S.

A TIMING probe, not a check of the sliced layer: its combine runs without indices and group mask (a pick that is
not local has a zero weight here), which is not the path the sliced layer takes (picks + group mask, the row of a
pick of another column is the skip value). The sliced layer's checks are test_hy4_sliced_cell.py (one chip, bit for
bit, an overfull column among the cases), test_hy4_shared_local.py and test_hy4_shared_moe.py."""

import os
import time

import pytest
import torch
from loguru import logger

import ttnn

S, K, H = 4096, 8, 6144
MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))


def timed(device, label, fn, repeats=5):
    out = fn()
    ttnn.synchronize_device(device)
    if MOCK:
        logger.info(f"HY4_G50S probe {label}: built (mock)")
        return out
    times = []
    for _ in range(repeats):
        ttnn.deallocate(out)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(device)
        times.append((time.perf_counter() - t0) * 1e3)
    logger.info(f"HY4_G50S probe {label}: {min(times):.2f} ms min of {repeats} ({[round(t, 2) for t in times]})")
    return out


@pytest.mark.parametrize("rows", [10336, 18400])
def test_back_half_stock_ops(device, rows):
    g = torch.Generator().manual_seed(0)
    dram = ttnn.DRAM_MEMORY_CONFIG
    x = ttnn.from_torch(
        torch.randn(1, 1, S, H, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=dram,
    )
    x_rm = timed(device, f"untilize x [{S}, {H}] bf16", lambda: ttnn.untilize(x, memory_config=dram))
    assert x_rm.layout == ttnn.ROW_MAJOR_LAYOUT and x_rm.dtype == ttnn.bfloat16, (x_rm.layout, x_rm.dtype)
    y_host = torch.randn(rows, H, generator=g)
    y = ttnn.from_torch(y_host, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
    y_rm = timed(device, f"untilize y [{rows}, {H}] bf8 -> row-major", lambda: ttnn.untilize(y, memory_config=dram))
    logger.info(f"HY4_G50S probe untilize of bf8 gives {y_rm.dtype} {y_rm.layout} {tuple(y_rm.shape)}")
    if y_rm.dtype != ttnn.bfloat16:
        y_rm = timed(device, "typecast to bf16", lambda: ttnn.typecast(y_rm, ttnn.bfloat16))
    # 2.26 picks a token local, the rest skipped
    local = torch.rand(S, K, generator=g) < 2.26 / K
    pairs = int(local.sum())
    assert pairs < rows
    row_index = torch.full((S, K), rows, dtype=torch.int64)
    row_index[local] = torch.randperm(pairs, generator=g)
    # skip_row only spares the read: a pick that is not local needs a zero weight (or indices and a dispatch table)
    weights = torch.where(local, torch.rand(S, K, generator=g), torch.zeros(())).to(torch.bfloat16)
    rm = lambda t, dtype: ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram
    )
    flat = rm(row_index.reshape(1, S * K).to(torch.int32), ttnn.uint32)
    ri = timed(device, "reshape row_index [1, S K] -> [1, 1, S, K] uint32", lambda: ttnn.reshape(flat, (1, 1, S, K)))
    idx = rm(torch.randint(0, 256, (S, K), generator=g).to(torch.int32), ttnn.uint16)
    idx_flat = timed(device, "reshape indices [S, K] -> [1, S K] uint16", lambda: ttnn.reshape(idx, (1, S * K)))
    w = rm(weights.reshape(1, 1, S, K), ttnn.bfloat16)
    y2 = y_rm if len(y_rm.shape) == 2 else ttnn.reshape(y_rm, (rows, H))
    out = timed(
        device,
        f"post_combine_reduce row-indexed, {pairs} rows of a [{rows}, {H}] table",
        lambda: ttnn.experimental.deepseek_prefill.post_combine_reduce(
            y2, w, expert_dim=3, combine_row_index=ri, skip_row=rows, output_memory_config=dram
        ),
    )
    if MOCK:
        return
    assert torch.equal(ttnn.to_torch(ri).reshape(S, K).long(), row_index)
    assert torch.equal(ttnn.to_torch(idx_flat).reshape(S, K).long(), ttnn.to_torch(idx).reshape(S, K).long())
    got = ttnn.to_torch(out).float().reshape(S, H)
    table = ttnn.to_torch(y2).float().reshape(rows, H)
    want = torch.zeros(S, H)
    for k in range(K):
        sel = local[:, k]
        want[sel] += weights[sel, k].float()[:, None] * table[row_index[sel, k]]
    err = (got - want).abs().amax(dim=1)
    bad = (err > 0.05 * want.abs().amax()).nonzero().flatten()
    n_local = local.sum(1)
    logger.info(
        f"HY4_G50S probe row-indexed reduce: {len(bad)} of {S} tokens off; first {bad[:12].tolist()}, last "
        f"{bad[-6:].tolist()}; picks of the bad ones {torch.bincount(n_local[bad], minlength=9).tolist()}, of all "
        f"{torch.bincount(n_local, minlength=9).tolist()}"
    )
    if len(bad):
        t = int(bad[0])
        ks = local[t].nonzero().flatten().tolist()
        parts = {k: weights[t, k].float() * table[row_index[t, k]] for k in ks}
        fit = {k: round(float((got[t] * parts[k]).sum() / (parts[k] * parts[k]).sum()), 3) for k in ks}
        logger.info(f"HY4_G50S probe token {t}: local picks {ks}, projection of the output on each pick's term {fit}")
    pcc = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1].item()
    logger.info(
        f"HY4_G50S probe row-indexed reduce vs torch: PCC {pcc:.6f}, out {out.dtype} {out.layout} {tuple(out.shape)}"
    )
    assert pcc > 0.999
