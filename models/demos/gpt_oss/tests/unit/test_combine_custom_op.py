# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The routed prefill's row-indexed combine as the model's own generic_op op (tt/experts/combine/op.py, the
post_combine_reduce kernels copied into kernels/: ttnn main + PR #67196, which batches a token's expert rows in c_0).

Device tests (one Blackhole chip, 1x1 mesh) build the inputs of prefill_routed.py's combine call: a [rows, H] bf16
expert-output table (rows = k*C + 32*(E_local - 1) + 32, the spare tile-row last), per-token [C, k] row positions
(uint32; a non-local slot points at the spare row, which is filled with NaN: the op must never read it), [C, k] bf16
router weights, [1, C, k] uint16 slot ids and a [1, E + 1] int32 dispatch table (-1: not on this device). They run
the chunk in combine blocks exactly as the model does (_combine_block's sizes, _row_view's zero-copy row views, so
later blocks start past row 0) and compare every block with an fp32 torch reference and with ttnn main's
post_combine_reduce on the same inputs (main streams row-indexed reads one row at a time; the arithmetic order is the
same, so the PCC must be ~1). Tokens with no local slot must come out exactly zero. The second block of a size must
hit the program cache (generic_op's and the op's own descriptor cache) with other addresses, and repeating a call
with unchanged addresses (the reused descriptor) must reproduce its output bit for bit.
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn

from ..test_factory import parametrize_mesh_with_fabric

H = 2880  # gpt-oss-20b hidden size
TOP_K = 4
NUM_EXPERTS = 32
E_LOCAL = 8  # local experts per device (4-device routed prefill)


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


def test_rejects_unsupported_inputs(expect_error):
    """Inputs outside gpt-oss's row-indexed configuration fail before touching the device."""
    from models.demos.gpt_oss.tt.experts.combine import post_combine_reduce

    with expect_error(AssertionError, "combine_row_index is required"):
        post_combine_reduce(None, None, None, None, expert_dim=1)
    with expect_error(AssertionError, "indices and expert_dispatch_table are required"):
        post_combine_reduce(None, None, None, None, expert_dim=1, combine_row_index=1, skip_row=0)
    with expect_error(AssertionError, "indices and expert_dispatch_table are required"):
        post_combine_reduce(None, None, 1, None, expert_dim=1, combine_row_index=1, skip_row=0)


def _inputs(C, gen):
    """Host tensors of one chunk of C tokens (module doc)."""
    rows = TOP_K * C + 32 * (E_LOCAL - 1) + 32
    spare = rows - 32
    local = torch.randperm(NUM_EXPERTS, generator=gen)[:E_LOCAL]
    table = torch.full((1, NUM_EXPERTS + 1), -1, dtype=torch.int32)
    table[0, local] = 0
    # top-k distinct slot ids per token; the first tokens of the chunk have no local slot at all
    ids = torch.rand(C, NUM_EXPERTS, generator=gen).argsort(dim=-1)[:, :TOP_K]
    non_local = torch.tensor([e for e in range(NUM_EXPERTS) if e not in set(local.tolist())])
    n_empty = min(5, C)
    ids[:n_empty] = non_local[torch.rand(n_empty, len(non_local), generator=gen).argsort(dim=-1)[:, :TOP_K]]
    is_local = table[0, ids] >= 0  # [C, k]
    pos = torch.randint(spare, (C, TOP_K), generator=gen)
    pos[~is_local] = spare
    w = torch.softmax(torch.randn(C, TOP_K, generator=gen), dim=-1).bfloat16()
    out_rm = (torch.randn(rows, H, generator=gen) * 2.0).bfloat16()
    out_rm[spare] = float("nan")  # a non-local slot's row: never read
    ref = (
        (w.float().unsqueeze(-1) * torch.where(is_local.unsqueeze(-1), out_rm[pos].float(), torch.zeros(1)))
        .sum(1)
        .reshape(C, H)
    )
    return SimpleNamespace(out_rm=out_rm, pos=pos, w=w, ids=ids, table=table, spare=spare, ref=ref, n_empty=n_empty)


def _run(mesh_device, C, Cs, out_mem):
    from models.demos.gpt_oss.tt.experts.combine import op as combine_op
    from models.demos.gpt_oss.tt.experts.combine import post_combine_reduce
    from models.demos.gpt_oss.tt.experts.prefill_routed import _row_view

    gen = torch.Generator().manual_seed(C + Cs)
    h = _inputs(C, gen)
    dram = ttnn.DRAM_MEMORY_CONFIG

    def dev(t, dtype):
        return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=dram)

    out_rm = dev(h.out_rm, ttnn.bfloat16)
    pos_tm = dev(h.pos.to(torch.int32), ttnn.uint32)
    w_rm = dev(h.w, ttnn.bfloat16)
    idx_rm = dev(h.ids.to(torch.int32).reshape(1, C, TOP_K), ttnn.uint16)
    table = dev(h.table, ttnn.int32)

    seen = set()  # block sizes already called once
    first = None
    for s in range(0, C, Cs):
        e = min(s + Cs, C)
        if s == 0 and e == C:
            block = [(pos_tm, False), (w_rm, False), (idx_rm, False)]
        else:
            block = [_row_view(pos_tm, 0, s, e - s), _row_view(w_rm, 0, s, e - s), _row_view(idx_rm, 1, s, e - s)]
        (pos_s, _), (w_s, _), (idx_s, _) = block
        kwargs = dict(expert_dim=1, output_memory_config=out_mem, combine_row_index=pos_s, skip_row=h.spare)

        before = (mesh_device.num_program_cache_entries(), len(combine_op._PROGRAMS))
        part = post_combine_reduce(out_rm, w_s, idx_s, table, **kwargs)
        after = (mesh_device.num_program_cache_entries(), len(combine_op._PROGRAMS))
        if e - s in seen:
            assert after == before, f"block [{s}, {e}): a second block of {e - s} tokens missed the cache"
        seen.add(e - s)
        assert part.dtype == ttnn.bfloat16 and part.layout == ttnn.TILE_LAYOUT
        assert list(part.shape) == [e - s, H], part.shape
        assert part.memory_config().buffer_type == out_mem.buffer_type
        got = ttnn.to_torch(part).float().reshape(e - s, H)

        main = ttnn.experimental.deepseek_prefill.post_combine_reduce(out_rm, w_s, idx_s, table, **kwargs)
        main = ttnn.to_torch(main).float().reshape(e - s, H)

        assert torch.isfinite(got).all(), f"block [{s}, {e}): NaN / Inf (the spare row was read?)"
        ref = h.ref[s:e]
        pcc_ref = _pcc(ref, got)
        assert pcc_ref >= 0.999, f"block [{s}, {e}): PCC {pcc_ref} against the torch reference"
        pcc_main = _pcc(main, got)
        assert pcc_main >= 0.99999, f"block [{s}, {e}): PCC {pcc_main} against ttnn main's post_combine_reduce"
        if s < h.n_empty:
            empty = got[: h.n_empty - s]
            assert torch.equal(empty, torch.zeros_like(empty)), "a token with no local slot is not zero"
        if first is None:
            first = (pos_s, w_s, idx_s, kwargs, got)
        ttnn.deallocate(part)
        for t, owned in block:
            if owned:
                ttnn.deallocate(t)

    # the first block again: unchanged inputs, a reused (or rebuilt, if the output moved) descriptor, same result
    pos_s, w_s, idx_s, kwargs, got0 = first
    again = post_combine_reduce(out_rm, w_s, idx_s, table, **kwargs)
    again2 = post_combine_reduce(out_rm, w_s, idx_s, table, **kwargs)
    assert torch.equal(ttnn.to_torch(again).float().reshape(got0.shape), got0), "repeated call differs"
    assert torch.equal(ttnn.to_torch(again2).float().reshape(got0.shape), got0), "repeated call differs"
    for t in (again, again2, out_rm, pos_tm, w_rm, idx_rm, table):
        ttnn.deallocate(t)


def _skip_unless_blackhole(mesh_device):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("the routed prefill combine runs on Blackhole")


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize(
    "C, block, out_mem",
    [
        (3072, "combine", "l1"),  # one block of ROUTED_COMBINE_BLOCK tokens: the full tensors, no views
        (8192, "combine", "l1"),  # 3072 + 3072 + 2048: later blocks are row views, the second one a cache hit
        (4096, "chunk", "dram"),  # bf16 output (tensor-parallel experts): the whole chunk as one DRAM block
        (32, "combine", "l1"),  # one 32-token chunk on one core
    ],
    ids=["3072-one-block", "8192-three-blocks", "4096-bf16-dram", "32-tokens"],
)
def test_combine_matches_reference(mesh_device, device_params, C, block, out_mem):
    from models.demos.gpt_oss.tt.experts.prefill_routed import ROUTED_COMBINE_BLOCK

    _skip_unless_blackhole(mesh_device)
    Cs = min(C, ROUTED_COMBINE_BLOCK) if block == "combine" else C  # PrefillRoutedExperts._combine_block
    mem = ttnn.L1_MEMORY_CONFIG if out_mem == "l1" else ttnn.DRAM_MEMORY_CONFIG
    _run(mesh_device, C, Cs, mem)


@parametrize_mesh_with_fabric([(1, 1)])
def test_rejects_bad_output_tensor(mesh_device, device_params, expect_error):
    """A preallocated output with 16x32 tiles, on the host, or on another mesh is rejected on every call, also after a
    valid call built the program (a cache hit: the key does not hold the output's tile or device). Another mesh: a
    stand-in for the output whose device has another id (a second mesh cannot be opened next to the test's own)."""
    from models.demos.gpt_oss.tt.experts.combine import post_combine_reduce

    _skip_unless_blackhole(mesh_device)
    C = 32
    h = _inputs(C, torch.Generator().manual_seed(7))
    dram = ttnn.DRAM_MEMORY_CONFIG

    def dev(t, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, **kw):
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh_device, memory_config=dram, **kw)

    out_rm = dev(h.out_rm, ttnn.bfloat16)
    pos = dev(h.pos.to(torch.int32), ttnn.uint32)
    w = dev(h.w, ttnn.bfloat16)
    idx = dev(h.ids.to(torch.int32).reshape(1, C, TOP_K), ttnn.uint16)
    table = dev(h.table, ttnn.int32)
    kwargs = dict(expert_dim=1, combine_row_index=pos, skip_row=h.spare)
    zeros = torch.zeros(C, H)
    good = dev(zeros, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    post_combine_reduce(out_rm, w, idx, table, output_tensor=good, **kwargs)  # (builds the program)
    ref = ttnn.to_torch(good).float().reshape(C, H)
    assert _pcc(h.ref, ref) >= 0.999
    small = dev(zeros, ttnn.bfloat16, ttnn.TILE_LAYOUT, tile=ttnn.Tile((16, 32)))
    with expect_error(AssertionError, "output_tensor must have 32x32 tiles"):
        post_combine_reduce(out_rm, w, idx, table, output_tensor=small, **kwargs)
    host = ttnn.from_torch(zeros, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(AssertionError, "output_tensor must be on combine_output's device"):
        post_combine_reduce(out_rm, w, idx, table, output_tensor=host, **kwargs)
    other = SimpleNamespace(id=lambda: mesh_device.id() + 1)
    elsewhere = SimpleNamespace(
        dtype=good.dtype,
        layout=good.layout,
        tile=good.tile,
        shape=good.shape,
        logical_volume=good.logical_volume,
        memory_config=good.memory_config,
        device=lambda: other,
    )
    with expect_error(AssertionError, "output_tensor must be on combine_output's device"):
        post_combine_reduce(out_rm, w, idx, table, output_tensor=elsewhere, **kwargs)
    # the valid output still works after the rejections (nothing was cached for them)
    post_combine_reduce(out_rm, w, idx, table, output_tensor=good, **kwargs)
    assert torch.equal(ttnn.to_torch(good).float().reshape(C, H), ref)
    for t in (small, good, out_rm, pos, w, idx, table):
        ttnn.deallocate(t)
