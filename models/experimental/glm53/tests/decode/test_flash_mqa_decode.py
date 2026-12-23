# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""``ttnn.experimental.deepseek.flash_mqa_decode`` (DeepSeek V4.1's MQA decode, ported to Wormhole) at GLM-5.3's
decode attention shape: one token's heads (8 per chip at TP8, 16 at TP4) over the index_topk = 2048 selected latent rows
``[latent (512) | rope (64)]``, K = the whole row, V = its latent (``head_dim_v = 512``), against torch. Q row-major or
in 32x32 tiles (the output takes Q's layout); valid lengths from one row to all, with partial (masked) chunks.
Its DEST is bf16 (the V4.1 design), so it is held to a looser bound than an fp32-DEST attention.

The traced timing case compares it with ``ttnn.transformer.flash_multi_latent_attention_decode`` as the decode step
called it (HiFi4, k_chunk_size 32)."""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tests.decode.test_width_sharded_all_reduce import traced_us
from models.experimental.glm53.tests.helpers import pcc
from models.experimental.glm53.tt.common import TPContext

ROWS, DK, DV = 2048, 576, 512
SCALE = 192**-0.5  # GLM-5.3's qk_head_dim ** -0.5


def reference(q: torch.Tensor, kv: torch.Tensor, n: int) -> torch.Tensor:
    s = (q.float() @ kv.float()[:n].T) * SCALE
    return torch.softmax(s, -1) @ kv.float()[:n, :DV]


def run(ctx, q, kv, n, layout):
    up = lambda t, dtype, lay: ttnn.from_torch(
        t,
        dtype=dtype,
        layout=lay,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    qt = up(q.reshape(1, 1, *q.shape), ttnn.bfloat16, layout)
    kvt = up(kv.reshape(1, 1, *kv.shape), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    lengths = up(torch.tensor([[[[n, 0]]]], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    ckc = ttnn.init_device_compute_kernel_config(  # as GLM53MLADecode runs it: HiFi3, bf16 DEST
        ctx.device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi3,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    fn = lambda: ttnn.experimental.deepseek.flash_mqa_decode(
        qt,
        kvt,
        lengths,
        scale=SCALE,
        k_chunk_size=64,
        num_s_blocks=8,
        head_dim_v=DV,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ckc,
    )
    return fn, fn(), (qt, kvt)


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("layout", ["rm", "tile"])
@pytest.mark.parametrize("n", [1, 64, 1000, 2048])
def test_flash_mqa_decode_glm(stage, heads, layout, n):
    ctx = TPContext(stage)
    torch.manual_seed(heads * 7 + n)
    q = torch.randn(heads, DK).bfloat16()
    kv = torch.randn(ROWS, DK).bfloat16()
    lay = ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
    _, out, _ = run(ctx, q, kv, n, lay)
    assert out.layout == lay and tuple(out.shape) == (1, 1, heads, DV)
    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(heads, DV)
    want = reference(q, kv, n)
    p = pcc(got, want)
    err = ((got - want).norm() / want.norm()).item()
    # bf16 DEST throughout (QK scores up to ~100 hold ~0.3 of rounding before the exp): ~2.5x the error of the fp32-DEST
    # flash_multi_latent_attention_decode on the same bf16 inputs (5-7% vs 2-2.5% relative at this scale).
    assert p > 0.998 and err < 0.08, f"pcc {p:.6f}, rel err {err:.3e}"


@pytest.mark.parametrize("heads", [8, 16])
def test_flash_mqa_decode_time(stage, heads):
    ctx = TPContext(stage)
    q = torch.randn(heads, DK).bfloat16()
    kv = torch.randn(ROWS, DK).bfloat16()
    fn, _, (qt, kvt) = run(ctx, q, kv, ROWS, ttnn.TILE_LAYOUT)
    pos = ttnn.from_torch(
        torch.tensor([ROWS - 1], dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=ctx.device,
        mesh_mapper=ctx.replicate(),
    )
    pc = ttnn.SDPAProgramConfig(
        compute_with_storage_grid_size=ctx.device.compute_with_storage_grid_size(),
        q_chunk_size=0,
        k_chunk_size=32,
        exp_approx_mode=False,
    )
    old = lambda: ttnn.transformer.flash_multi_latent_attention_decode(
        qt,
        kvt,
        head_dim_v=DV,
        cur_pos_tensor=pos,
        scale=SCALE,
        program_config=pc,
        compute_kernel_config=ctx.hifi4,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    print(
        f"\n{heads} heads x {ROWS} rows: flash_mqa_decode {traced_us(ctx.device, fn):.1f} us, "
        f"flash_multi_latent_attention_decode {traced_us(ctx.device, old):.1f} us"
    )


def run_tokens(ctx, q, kv, ns, layout, kv_layout=ttnn.TILE_LAYOUT):
    """Token rows: q [T, heads, DK] (token-major rows), kv [T, ROWS, DK] (token j's own selected block), ns[j] rows."""
    T, heads = q.shape[0], q.shape[1]
    up = lambda t, dtype, lay: ttnn.from_torch(
        t,
        dtype=dtype,
        layout=lay,
        device=ctx.device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ctx.replicate(),
    )
    qt = up(q.reshape(1, 1, T * heads, DK), ttnn.bfloat16, layout)
    kvt = up(kv.reshape(1, 1, T * ROWS, DK), ttnn.bfloat16, kv_layout)
    pairs = [v for n in ns for v in (n, 0)]
    lengths = up(torch.tensor([[[pairs]]], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
    ckc = ttnn.init_device_compute_kernel_config(
        ctx.device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi3,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )
    fn = lambda: ttnn.experimental.deepseek.flash_mqa_decode(
        qt,
        kvt,
        lengths,
        scale=SCALE,
        k_chunk_size=64,
        num_s_blocks=8,
        head_dim_v=DV,
        num_rows=T,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=ckc,
    )
    return fn, fn(), (qt, kvt, lengths)


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("layout", ["rm", "tile"])
@pytest.mark.parametrize("ns", [(1, 2), (64, 65), (1000, 1001), (2048, 2048), (2047, 2048), (70, 2048, 1, 600)])
@pytest.mark.parametrize("kv_layout", ["kv_tile", "kv_rm"])
def test_flash_mqa_decode_token_rows(stage, heads, layout, ns, kv_layout):
    """Two tokens of a speculative verify step (the bonus token and the MTP draft), each over its own top-k rows."""
    ctx = TPContext(stage)
    T = len(ns)
    if heads // 8 * T > ctx.device.compute_with_storage_grid_size().y:
        pytest.skip("more token rows than the grid holds")
    torch.manual_seed(heads * 13 + ns[0])
    q = torch.randn(T, heads, DK).bfloat16()
    kv = torch.randn(T, ROWS, DK).bfloat16()
    lay = ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
    kv_lay = ttnn.ROW_MAJOR_LAYOUT if kv_layout == "kv_rm" else ttnn.TILE_LAYOUT
    _, out, _ = run_tokens(ctx, q, kv, ns, lay, kv_lay)
    got = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float()
    if layout == "tile":
        # [1, heads, T, DV] in (T, 32) tiles: head h's tokens in one tile row
        assert out.layout == lay and tuple(out.shape) == (1, heads, T, DV)
        assert tuple(out.tile.tile_shape) == (T, 32)
        got = got.reshape(heads, T, DV).transpose(0, 1)
    else:
        assert tuple(out.shape) == (1, 1, T * heads, DV)
        got = got.reshape(T, heads, DV)
    for j, n in enumerate(ns):
        want = reference(q[j], kv[j], n)
        p = pcc(got[j], want)
        err = ((got[j] - want).norm() / want.norm()).item()
        assert p > 0.998 and err < 0.08, f"token {j} (n {n}): pcc {p:.6f}, rel err {err:.3e}"


@pytest.mark.parametrize("heads", [8])
def test_flash_mqa_decode_token_rows_time(stage, heads):
    """Two tokens in one token-rows call vs the one-token op twice."""
    ctx = TPContext(stage)
    q = torch.randn(2, heads, DK).bfloat16()
    kv = torch.randn(2, ROWS, DK).bfloat16()
    fn2, _, _ = run_tokens(ctx, q, kv, (ROWS, ROWS), ttnn.TILE_LAYOUT)
    fn_rm, _, _ = run_tokens(ctx, q, kv, (ROWS, ROWS), ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)
    fn1, _, _ = run(ctx, q[0], kv[0], ROWS, ttnn.TILE_LAYOUT)
    print(
        f"\n{heads} heads x {ROWS} rows: 2 tokens in one call {traced_us(ctx.device, fn2):.1f} us "
        f"(kv row-major: {traced_us(ctx.device, fn_rm):.1f} us), "
        f"one token {traced_us(ctx.device, fn1):.1f} us"
    )


@pytest.mark.parametrize("heads", [8])
@pytest.mark.parametrize("s_blocks", [8, 12, 16])
@pytest.mark.parametrize("ns", [(1, 2), (70, 71), (1025, 1026), (2048, 2048)])
def test_flash_mqa_decode_picks(stage, heads, s_blocks, ns):
    """``picks`` / ``page_table``: every core reads its token's picked rows straight from the paged row-major cache,
    through a page table that is not the identity. ``s_blocks`` past the grid's width runs a token's groups over
    several core rows."""
    ctx = TPContext(stage)
    grid = ctx.device.compute_with_storage_grid_size()
    n_cores, T = grid.x * grid.y, len(ns)
    max_seq, block = 8192, 32
    if s_blocks * T * (heads // 8) > n_cores:
        pytest.skip("more S-blocks than the grid holds")
    torch.manual_seed(ns[0])
    q = torch.randn(T, heads, DK).bfloat16()
    cache = torch.randn(max_seq, DK).bfloat16()
    table = torch.randperm(max_seq // block)
    keys = [torch.randperm(max_seq)[:n].sort().values for n in ns]
    paged = torch.empty(max_seq // block, 1, block, DK, dtype=torch.bfloat16)
    paged[table] = cache.reshape(-1, 1, block, DK)  # logical block b lives in physical block table[b]
    picks = torch.zeros(1, 1, T, 4 + ROWS, dtype=torch.int64)
    for t, k in enumerate(keys):
        picks[0, 0, t, 0] = len(k)
        picks[0, 0, t, 4 : 4 + len(k)] = k
    dram = ttnn.DRAM_MEMORY_CONFIG
    up = lambda t, dtype, lay, mem=dram: ttnn.from_torch(
        t, dtype=dtype, layout=lay, device=ctx.device, memory_config=mem, mesh_mapper=ctx.replicate()
    )
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    replica = ttnn.create_sharded_memory_config(
        (T, 4 + ROWS),
        core_grid=cores,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    rm = ttnn.ROW_MAJOR_LAYOUT
    qt = up(q.reshape(1, 1, T * heads, DK), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    lengths = up(torch.tensor([[[[v for n in ns for v in (n, 0)]]]], dtype=torch.int32), ttnn.int32, rm)
    ckc = ttnn.init_device_compute_kernel_config(
        ctx.device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi3,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=False,
    )

    def mqa(kv, **extra):
        out = ttnn.experimental.deepseek.flash_mqa_decode(
            qt,
            kv,
            lengths,
            scale=SCALE,
            k_chunk_size=64,
            num_s_blocks=s_blocks,
            head_dim_v=DV,
            num_rows=T,
            memory_config=dram,
            compute_kernel_config=ckc,
            **extra,
        )
        return ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float().reshape(heads, T, DV).transpose(0, 1)

    got = mqa(
        up(paged, ttnn.bfloat16, rm),
        picks=up(picks.repeat(n_cores, 1, 1, 1), ttnn.uint32, rm, replica),
        page_table=up(table.reshape(1, -1).to(torch.int32), ttnn.int32, rm),
    )
    gathered = torch.zeros(T, ROWS, DK, dtype=torch.bfloat16)
    for t, k in enumerate(keys):
        gathered[t, : len(k)] = cache[k]
    want = mqa(up(gathered.reshape(1, 1, T * ROWS, DK), ttnn.bfloat16, rm))
    assert torch.equal(got, want), "the picked rows differ from the gathered ones"
    for t, k in enumerate(keys):
        assert pcc(got[t], reference(q[t], cache[k], len(k))) > 0.99
