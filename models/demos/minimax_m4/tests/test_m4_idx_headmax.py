# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Index-score head max (chunked.idx_headmax): the batched matmul + halving maximum tree ("tree", default) and the
per-head matmul + running maximum ("loop") select the same top-k blocks as the matmul + ttnn.max(dim=1) path
("reduce") at long context, measured against an fp32 torch reference.

At G = 2560 pooled keys the two device paths are bit-exact; at larger G the matmul blocking differs and the scores
differ by a few bf16 ulp, which can only flip near-tied blocks. Gate: the loop's top-k recall vs fp32 is within 0.5
percentage points of the reduce path's (and >= 0.97 absolute), for loop and tree, at C5120 shapes (640 rows per chip, 16 heads, D 128).
One chip, no fabric."""

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.minimax_m4.reference import golden

CL, HEADS, D, KPB, TOPK = 640, 16, 128, 4, 128  # rows per chip, index heads, head dim, pooled keys per block, top-k


def _up(dev, t):
    return ttnn.from_torch(
        t, device=dev, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _topk_blocks(scores: torch.Tensor) -> torch.Tensor:
    """[cl, G] scores -> [cl, TOPK] block ids (max over the KPB pooled keys of each block)."""
    blocks = scores.float().reshape(scores.shape[0], -1, KPB).amax(dim=-1)
    return blocks.topk(TOPK, dim=-1).indices


def _recall(sel: torch.Tensor, ref: torch.Tensor) -> float:
    hit = (sel[:, :, None] == ref[:, None, :]).any(dim=-1).float()
    return hit.mean().item()


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.parametrize("G", [2560, 10240, 40960], ids=["8K", "32K", "128K"])
def test_m4_idx_headmax(device, G, m4_threshold):
    g = torch.Generator().manual_seed(5)
    # Roped, normed index queries and pooled keys are O(1) per element; correlate keys with a few query directions so
    # the top-k has structure (pure noise would make every block a near tie).
    q = torch.randn(1, HEADS, CL, D, generator=g)
    k = (
        torch.randn(1, 1, G, D, generator=g) * 0.5
        + 0.5 * q[0, :, torch.randint(0, CL, (G,), generator=g)].mean(0)[None, None]
    )
    qd, kd = _up(device, q), _up(device, k)

    s = ttnn.matmul(ttnn.reshape(qd, (1, 1, HEADS * CL, D)), kd, transpose_b=True)
    red = ttnn.to_torch(ttnn.max(ttnn.reshape(s, (1, HEADS, CL, G)), dim=1, keepdim=True))[0, 0]
    m = None
    for h in range(HEADS):
        sh = ttnn.matmul(ttnn.slice(qd, [0, h, 0, 0], [1, h + 1, CL, D]), kd, transpose_b=True)
        m = sh if m is None else ttnn.maximum(m, sh)
    loop = ttnn.to_torch(m)[0, 0]
    t, n = ttnn.matmul(qd, kd, transpose_b=True), HEADS  # [1,16,CL,G]
    while n > 1:
        n //= 2
        t = ttnn.maximum(ttnn.slice(t, [0, 0, 0, 0], [1, n, CL, G]), ttnn.slice(t, [0, n, 0, 0], [1, 2 * n, CL, G]))
    tree = ttnn.to_torch(t)[0, 0]
    # fused (P5): indexer_score_msa with reduce_max -- per-head scores stay in L1, max in DEST; no causal mask.
    pc = ttnn.IndexerScoreProgramConfig(q_chunk_size=32, k_chunk_size=128, head_group_size=0)
    fz = ttnn.experimental.indexer_score_msa(
        qd, kd, num_groups=1, chunk_start_idx=0, program_config=pc, reduce_max=True, causal=False
    )
    fused = ttnn.to_torch(fz).reshape(CL, G)

    qb, kb = q.bfloat16().float(), k.bfloat16().float()  # the device inputs, in fp32 math
    ref = torch.einsum("hcd,gd->hcg", qb[0], kb[0, 0]).amax(dim=0)  # unscaled head max (error reporting only)
    # Golden block selection from the reference seam (scaled by D^-0.5: same order).
    r_ref = golden.block_scores(golden.load_config(), qb[0].permute(1, 0, 2), kb[0, 0]).topk(TOPK, dim=-1).indices
    bar = m4_threshold("idx_headmax.recall")
    rec_red, rec_loop = _recall(_topk_blocks(red), r_ref), _recall(_topk_blocks(loop), r_ref)
    rec_tree = _recall(_topk_blocks(tree), r_ref)
    rec_fused = _recall(_topk_blocks(fused), r_ref)
    agree = _recall(_topk_blocks(loop), _topk_blocks(red))
    print(
        f"G={G}: top-{TOPK} recall vs fp32: reduce {rec_red:.4f}, loop {rec_loop:.4f}, tree {rec_tree:.4f}, fused {rec_fused:.4f}; loop vs reduce {agree:.4f}; "
        f"max|loop-reduce| {(loop.float() - red.float()).abs().max().item():.4g}; "
        f"max|tree-loop| {(tree.float() - loop.float()).abs().max().item():.4g}; "
        f"max|fused-loop| {(fused.float() - loop.float()).abs().max().item():.4g}, "
        f"fused-vs-fp32 max err {(fused.float() - ref).abs().max().item():.4g}"
    )
    assert rec_loop >= bar, f"loop recall {rec_loop:.4f} < {bar}"
    assert rec_loop >= rec_red - 0.005, f"loop recall {rec_loop:.4f} below reduce {rec_red:.4f} - 0.005"
    assert rec_tree >= bar, f"tree recall {rec_tree:.4f} < {bar}"
    assert rec_tree >= rec_red - 0.005, f"tree recall {rec_tree:.4f} below reduce {rec_red:.4f} - 0.005"

    assert rec_fused >= bar, f"fused recall {rec_fused:.4f} < {bar}"
    assert rec_fused >= rec_red - 0.005, f"fused recall {rec_fused:.4f} below reduce {rec_red:.4f} - 0.005"
