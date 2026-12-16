# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gpt-oss's prefill RoPE with the KC1 cos / sin reuse as the model's own generic_op op (tt/rope/op.py, the
rotary_embedding_llama interleaved kernels copied into tt/rope/kernels with the ROPE_KC1 reader / writer of PR #69609).

The device tests (one Blackhole chip, 1x1 mesh; one case also on the 1x4 mesh the model runs on) build the inputs of
attention/prefill.py's apply_rope at served shapes: Q ([B, 16, S, 64], 16 local heads) and K ([B, 2, S, 64]) with
head-broadcast cos / sin [1, 1, S, 64] and the [1, 1, 32, 32] rotation tile, all bf16 DRAM interleaved. For each call
that takes the KC1 path (the interleaved factory with RELOAD_IMPL == 1) the op must be bit-identical to
ttnn.experimental.rotary_embedding_llama in prefill mode, whatever TT_ROPE_KC1 the process has (KC1 reads the same
tiles into the same compute, so ttnn's flag-off output is the reference, and needs nothing from #69609's ttnn change),
and match a torch reference (PCC). A second call of the same shapes with new data must hit the program cache
(generic_op's and the op's own) and still match ttnn bit for bit. Calls that never take the KC1 path (RELOAD_IMPL == 0:
short Q, K up to 16K, the drafter's prompt-context and context-pass shapes) must be rejected by the op and sent to
ttnn by rotary_embedding_llama_prefill.

ttnn reads TT_ROPE_KC1 once per process: run the file once without it (ttnn = main's kernels) and once with
TT_ROPE_KC1=1 (on a build with #69609's ttnn change, ttnn = its KC1 kernels; rotary_embedding_llama_prefill then
routes to this op).
"""

import os

import pytest
import torch
from loguru import logger

import ttnn

from ..test_factory import parametrize_mesh_with_fabric

HEAD_DIM = 64  # gpt-oss head_dim
Q_HEADS, KV_HEADS = 16, 2  # per device (64 / 8 heads over TP 4)
DRAFT_KV_HEADS, DRAFT_LAYERS = 2, 8  # the DFlash drafter's K heads per device and layers (its context pass: 16 heads)


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.double().flatten(), b.double().flatten()]))[0, 1])


def _cos_sin(S, theta=150000.0):
    """Meta-layout rope rows [1, 1, S, 64]: pair i's angle pos * theta^(-2i/64) in columns 2i and 2i + 1."""
    freqs = theta ** (-torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
    ang = torch.arange(S).float()[:, None] * freqs[None]
    ang = ang.repeat_interleave(2, dim=-1)
    return torch.cos(ang)[None, None].bfloat16(), torch.sin(ang)[None, None].bfloat16()


def _trans():
    from models.tt_transformers.tt.common import get_rot_transformation_mat

    return get_rot_transformation_mat(dhead=HEAD_DIM).reshape(1, 1, 32, 32).bfloat16()


def _reference(x, cos, sin, trans):
    """x * cos + (x @ T per 32-column tile) * sin in fp32 (rotary_embedding_llama's prefill math)."""
    xf = x.float()
    rot = (xf.reshape(*x.shape[:-1], -1, 32) @ trans.float()[0, 0]).reshape(x.shape)
    return xf * cos.float() + rot * sin.float()


def _dev(mesh_device, t):
    return ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _host(mesh_device, t):
    """The first device's copy of a replicated tensor."""
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0])


def _skip_unless_blackhole(mesh_device):
    if not ttnn.device.is_blackhole(mesh_device):
        pytest.skip("gpt-oss's KC1 prefill RoPE runs on Blackhole")


def test_plan_matches_factory():
    """The work split ports the factory's: the reload choice for a few grids and shapes (host only)."""
    from models.demos.gpt_oss.tt.rope.op import plan

    cos = [1, 1, 4096, 64]
    # 128 sequence tiles over 110 cores: 2 per core, no head split -> 16 heads x 2 rows = 32 > 8: RELOAD_IMPL 1
    assert plan(11, 10, [1, 16, 4096, 64], cos, cos).reload
    # the same with K's 2 heads: 4 rows per core, RELOAD_IMPL 0
    assert not plan(11, 10, [1, 2, 4096, 64], cos, cos).reload
    # one sequence tile: the idle cores split the 16 heads one each, 1 row per core
    c32 = [1, 1, 32, 64]
    p = plan(11, 10, [1, 16, 32, 64], c32, c32)
    assert not p.reload and p.heads_per_core == 1
    assert sum(1 for r in p.ranges if r[1] > r[0]) == 16  # 16 busy cores
    # freq_per_head (one head, cos per head) always reloads
    assert plan(11, 10, [1, 1, 32, 64], c32, c32).reload


def _run_case(mesh_device, B, H, S, seed, expect_error):
    from models.demos.gpt_oss.tt.rope import op as rope_op

    cos_t, sin_t = _cos_sin(S)
    trans_t = _trans()
    cos, sin, trans = _dev(mesh_device, cos_t), _dev(mesh_device, sin_t), _dev(mesh_device, trans_t)
    grid = mesh_device.compute_with_storage_grid_size()
    shape = [B, H, S, HEAD_DIM]
    p = rope_op.plan(grid.x, grid.y, shape, cos_t.shape, sin_t.shape)
    logger.info(
        f"TT_ROPE_KC1={os.environ.get('TT_ROPE_KC1', '')!r} grid {grid.x}x{grid.y} input {shape}: RELOAD_IMPL "
        f"{int(p.reload)} ({p.heads_per_core} heads x {p.seq_per_core} sequence tiles per core)"
    )

    def inputs(seed_):
        g = torch.Generator().manual_seed(seed_)
        x_t = (torch.randn(shape, generator=g) * 2.0).bfloat16()
        return x_t, _dev(mesh_device, x_t)

    x_t, x = inputs(seed)
    main = ttnn.experimental.rotary_embedding_llama(x, cos, sin, trans, is_decode_mode=False)
    main_h = _host(mesh_device, main)
    ref = _reference(x_t, cos_t, sin_t, trans_t)
    assert _pcc(ref, main_h.float()) >= 0.9999

    # what the model calls: this op only with TT_ROPE_KC1=1 on a KC1-path call; always ttnn's output bits
    routed = rope_op.rotary_embedding_llama_prefill(x, cos, sin, trans)
    assert torch.equal(_host(mesh_device, routed), main_h), "rotary_embedding_llama_prefill differs from ttnn"
    ttnn.deallocate(routed)

    if not p.reload:
        with expect_error(AssertionError, "RELOAD_IMPL == 0"):
            rope_op.rotary_embedding_llama_kc1(x, cos, sin, trans)
        for t in (main, x, cos, sin, trans):
            ttnn.deallocate(t)
        return False

    got = rope_op.rotary_embedding_llama_kc1(x, cos, sin, trans)
    # (the program cache is on, so the cache-hit check below means something)
    assert mesh_device.num_program_cache_entries() > 0, "the program cache is off"
    assert got.dtype == ttnn.bfloat16 and got.layout == ttnn.TILE_LAYOUT and list(got.shape) == shape
    assert got.memory_config() == x.memory_config()
    got_h = _host(mesh_device, got)
    assert torch.equal(got_h, main_h), (
        f"KC1 op differs from ttnn: {(got_h != main_h).sum().item()} of {got_h.numel()} elements, "
        f"max |diff| {(got_h.float() - main_h.float()).abs().max().item()}"
    )
    pcc = _pcc(ref, got_h.float())
    assert pcc >= 0.9999, f"PCC {pcc} against the torch reference"

    # same shapes, new data: a program cache hit (generic_op's cache and the op's own), still ttnn's bits
    x2_t, x2 = inputs(seed + 1)
    before = (mesh_device.num_program_cache_entries(), len(rope_op._PROGRAMS))
    got2 = rope_op.rotary_embedding_llama_kc1(x2, cos, sin, trans)
    after = (mesh_device.num_program_cache_entries(), len(rope_op._PROGRAMS))
    assert after == before, f"the repeat call missed the program cache: {before} -> {after}"
    main2 = ttnn.experimental.rotary_embedding_llama(x2, cos, sin, trans, is_decode_mode=False)
    assert torch.equal(_host(mesh_device, got2), _host(mesh_device, main2)), "the cached program differs from ttnn"
    assert not torch.equal(_host(mesh_device, got2), got_h), "the cached program kept the first call's input"
    # an L1 output (the drafter's context-pass form, memory_config=L1)
    if B * H * S * HEAD_DIM * 2 <= 8 * 1024 * 1024:
        got3 = rope_op.rotary_embedding_llama_kc1(x2, cos, sin, trans, memory_config=ttnn.L1_MEMORY_CONFIG)
        assert got3.memory_config().buffer_type == ttnn.BufferType.L1
        assert torch.equal(_host(mesh_device, got3), _host(mesh_device, main2)), "L1 output differs"
        ttnn.deallocate(got3)
    for t in (main, main2, got, got2, x, x2, cos, sin, trans):
        ttnn.deallocate(t)
    return True


# (B, H, S, takes the KC1 path on the P300 compute grid, 12 x 10)
CASES = [
    (1, Q_HEADS, 32, False),  # one tile row: heads split over idle cores
    (1, Q_HEADS, 512, False),
    (1, Q_HEADS, 1024, True),
    (1, Q_HEADS, 4096, True),
    (1, Q_HEADS, 8192, True),
    (1, Q_HEADS, 32768, True),
    (1, KV_HEADS, 4096, False),
    (1, KV_HEADS, 16384, True),  # K: 5 sequence tiles x 2 heads per core
    (4, Q_HEADS, 1024, True),  # batched prefill
    (1, DRAFT_KV_HEADS, 2048, False),  # the drafter's prompt-context chunk (draft.py / batched.py add_prompt_context)
    (1, DRAFT_KV_HEADS * DRAFT_LAYERS, 256, False),  # the drafter's context pass (batched.py context, 32 users x 8)
]


@parametrize_mesh_with_fabric([(1, 1)])
@pytest.mark.parametrize("B, H, S, kc1", CASES, ids=[f"b{b}-h{h}-s{s}" for b, h, s, _ in CASES])
def test_rope_kc1_matches_ttnn(mesh_device, device_params, B, H, S, kc1, expect_error):
    _skip_unless_blackhole(mesh_device)
    grid = mesh_device.compute_with_storage_grid_size()
    took = _run_case(mesh_device, B, H, S, seed=S + H + B, expect_error=expect_error)
    if (grid.x, grid.y) == (12, 10):
        assert took == kc1, f"expected the KC1 path {kc1} for B={B} H={H} S={S}"


@parametrize_mesh_with_fabric([(1, 4)])
def test_rope_kc1_mesh(mesh_device, device_params):
    """The 1x4 mesh the model runs on (replicated inputs): every device's output matches ttnn's."""
    from models.demos.gpt_oss.tt.rope import op as rope_op

    _skip_unless_blackhole(mesh_device)
    cos_t, sin_t = _cos_sin(4096)
    x_t = (torch.randn([1, Q_HEADS, 4096, HEAD_DIM], generator=torch.Generator().manual_seed(7)) * 2.0).bfloat16()
    x, cos, sin, trans = (_dev(mesh_device, t) for t in (x_t, cos_t, sin_t, _trans()))
    got = rope_op.rotary_embedding_llama_kc1(x, cos, sin, trans)
    main = ttnn.experimental.rotary_embedding_llama(x, cos, sin, trans, is_decode_mode=False)
    for g, m in zip(ttnn.get_device_tensors(got), ttnn.get_device_tensors(main)):
        assert torch.equal(ttnn.to_torch(g), ttnn.to_torch(m)), "a device's output differs from ttnn"
