# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device test for ttnn.experimental.deepseek_prefill.rotary_embedding_indexed.

The op applies rotary embedding to a per-chip input chunk, indexing into SP-sharded cos/sin caches
at a per-device offset derived on-device from a single global valid-KV length `kv_actual_global`.
The cos/sin caches are sharded in block-cyclic order keyed by the per-chip chunk size, so the
boundary chip's older-then-wrap token layout is read with a single contiguous `update_idxt` offset.

This mirrors test_deepseek_prefill_update_padded_kv_cache.py: the same `_rotated_chip_positions`
math gives, per (chip, local row), the global position that row carries; the test rotates a random
input chunk on device and PCCs against a torch RoPE reference applied at those global positions.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3.reference.modeling_deepseek import rotate_half
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import fabric2d_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tt.mla.rope import get_rot_transformation_mat
from models.demos.deepseek_v3_d_p.tt.mla.utils import block_cyclic_reorder
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc

# RoPE is applied to the qk_rope_head_dim slice (64) in MLA. The op is dtype-agnostic; we use a
# self-consistent Meta-style cos/sin so the test validates the per-device indexing/offset logic
# (the new behavior) -- the rotary math itself is already covered by test_rope_prefill.py.
ROPE_HEAD_DIM = 64


# The per-device rank must produce the same result with and without fabric.
_TRACE_REGION = {"trace_region_size": 2 * 1024 * 1024}


def _fabric_params(mesh, **overrides):
    """Full-box fabric for this mesh shape (Blackhole brings fabric up on the whole box only)."""
    rows, cols = mesh
    params = torus_xy_device_params(**overrides) if mesh == (8, 4) else fabric2d_device_params(**overrides)
    kind = "torus-xy" if mesh == (8, 4) else "fabric2d"
    return pytest.param(
        mesh,
        params,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=mesh, topology=f"mesh-{rows}x{cols}"),
        id=f"{kind}-{rows}x{cols}",
    )


def _mesh_variants(mesh, **overrides):
    """The mesh without fabric and with it."""
    rows, cols = mesh
    return [pytest.param(mesh, dict(overrides), id=f"{rows}x{cols}"), _fabric_params(mesh, **overrides)]


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param((1, 4), _TRACE_REGION, id="1x4"),
        pytest.param((4, 1), _TRACE_REGION, id="4x1"),
        *_mesh_variants((2, 2), **_TRACE_REGION),
        _fabric_params((8, 4), **_TRACE_REGION),
    ],
    indirect=True,
)
def test_rotary_embedding_indexed_sequence_subshards(mesh_device, expect_error):
    """Early TP partition must commute with RoPE, including rotated starts and metadata replay.

    Cos/sin retain the original SP slabs. Compare against full-slab RoPE then partition, and retain
    one captured metadata program while changing chunk starts.
    """
    sp_axis, tp_axis = 0, 1
    sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[tp_axis]
    chunk_local = 128 * tp
    chunk_global = chunk_local * sp
    cos, sin = _make_cos_sin(4 * chunk_global, ROPE_HEAD_DIM)
    dims = [None, None]
    dims[sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=dims)

    def upload(tensor, mesh_mapper=mapper):
        return ttnn.from_torch(
            tensor, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mesh_mapper
        )

    cos_tt = upload(block_cyclic_reorder(cos, chunk_local, sp, seq_dim=2))
    sin_tt = upload(block_cyclic_reorder(sin, chunk_local, sp, seq_dim=2))
    trans_tt = upload(get_rot_transformation_mat(), ttnn.ReplicateTensorToMesh(mesh_device))
    torch.manual_seed(42)
    full_q = upload(torch.randn(1, 8, chunk_global, ROPE_HEAD_DIM, dtype=torch.bfloat16))
    local_q = ttnn.mesh_partition(full_q, dim=2, cluster_axis=tp_axis)
    metadata = ttnn.from_torch(
        torch.zeros((1, 1, 1, 1), dtype=torch.int64),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed

    def local_rope(start):
        return rope(local_q, cos_tt, sin_tt, trans_tt, start, sp_axis, seq_subshard_axis=tp_axis)

    with expect_error(RuntimeError, "different mesh axis"):
        rope(local_q, cos_tt, sin_tt, trans_tt, 0, sp_axis, seq_subshard_axis=sp_axis)
    with expect_error(RuntimeError, "must be non-empty"):
        rope(
            local_q,
            cos_tt,
            sin_tt,
            trans_tt,
            0,
            sp_axis,
            seq_subshard_axis=tp_axis,
            sub_core_grids=ttnn.CoreRangeSet([]),
        )
    # On an offset set of two ranges (fewer cores than the work splits over): the same result.
    sub_core_grids = ttnn.CoreRangeSet([ttnn.CoreRange((1, 0), (3, 1)), ttnn.CoreRange((5, 5), (6, 5))])
    for start in (0, chunk_local + 32):
        on_all = local_rope(start)
        on_some = rope(
            local_q, cos_tt, sin_tt, trans_tt, start, sp_axis, seq_subshard_axis=tp_axis, sub_core_grids=sub_core_grids
        )
        assert torch.equal(
            ttnn.to_torch(
                on_all, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape)
            ),
            ttnn.to_torch(
                on_some, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape)
            ),
        )
        ttnn.deallocate(on_all)
        ttnn.deallocate(on_some)

    # Warm the exact metadata program before capturing. The captured output owns its allocation
    # through all replays; only the metadata value changes in place.
    warm = local_rope(metadata)
    ttnn.synchronize_device(mesh_device)
    ttnn.deallocate(warm)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced_out = local_rope(metadata)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape)
    entries = None
    try:
        # Include a TP window crossing a block-cyclic slab boundary at a rotated chunk start.
        for start in (0, chunk_global, chunk_local + 32, 2 * chunk_global + chunk_local - 32):
            full_out = rope(full_q, cos_tt, sin_tt, trans_tt, start, sp_axis)
            expected = ttnn.mesh_partition(full_out, dim=2, cluster_axis=tp_axis)
            scalar_out = local_rope(start)
            host_start = ttnn.from_torch(
                torch.tensor([start], dtype=torch.int64).reshape(1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(host_start, metadata)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            reference = ttnn.to_torch(expected, mesh_composer=composer)
            assert torch.equal(reference, ttnn.to_torch(scalar_out, mesh_composer=composer))
            assert torch.equal(reference, ttnn.to_torch(traced_out, mesh_composer=composer))
            if entries is None:
                entries = mesh_device.num_program_cache_entries()
            assert mesh_device.num_program_cache_entries() == entries
            for tensor in (full_out, expected, scalar_out):
                ttnn.deallocate(tensor)
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(traced_out)


@pytest.mark.parametrize("mesh_device, device_params", [_fabric_params((2, 4)), _fabric_params((8, 4))], indirect=True)
@pytest.mark.parametrize("tensor_kind", ["Q", "KV"])
@pytest.mark.timeout(0)
def test_rotary_embedding_indexed_on_offset_submesh(mesh_device, tensor_kind):
    """Bottom half of the box: fabric chip ids are not the submesh's row-major order. Checked against torch."""
    rows, cols = mesh_device.shape
    submesh = mesh_device.create_submesh(ttnn.MeshShape(rows // 2, cols), offset=ttnn.MeshCoordinate(rows // 2, 0))
    test_rotary_embedding_indexed_multi_iteration_prefill(
        submesh, "small", 2, 4, 512, tensor_kind, "padded_partial", ttnn.bfloat16, False, False
    )


def _make_cos_sin(max_seq, head_dim):
    """Meta-style cos/sin [1, 1, max_seq, head_dim] = [c0,c0,c1,c1,...] -- same layout as
    get_cos_sin_matrix, so rotate_half(meta_style=True) is the matching reference."""
    half = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    angles = torch.outer(torch.arange(max_seq, dtype=torch.float32), inv_freq)  # [max_seq, half]
    cos = torch.stack((angles.cos(), angles.cos()), dim=-1).flatten(-2)  # [max_seq, head_dim]
    sin = torch.stack((angles.sin(), angles.sin()), dim=-1).flatten(-2)
    return cos.unsqueeze(0).unsqueeze(0).to(torch.bfloat16), sin.unsqueeze(0).unsqueeze(0).to(torch.bfloat16)


def _rotated_chip_positions(kv_actual, sp, chunk_local):
    """Global token position carried by each chip-local input row, mirroring the writer kernel's
    update_idxt math (identical to the kv-cache op test). positions[c][r] is the global position
    chip c's r-th input row maps to. Slab-aware (handles kv_actual spanning multiple slabs)."""
    C = chunk_local
    chunk_global = sp * C
    boundary_slab = kv_actual // chunk_global
    boundary_chip = (kv_actual // C) % sp
    boundary_offset = kv_actual % C
    positions = [[0] * C for _ in range(sp)]
    for c in range(sp):
        if c < boundary_chip:
            update_idxt = (boundary_slab + 1) * C
        elif c == boundary_chip:
            update_idxt = boundary_slab * C + boundary_offset
        else:
            update_idxt = boundary_slab * C
        for r in range(C):
            lr = update_idxt + r  # local cache row this input row lands in
            positions[c][r] = (lr // C) * chunk_global + c * C + (lr % C)
    return positions


_MESHES = [(2, 2), (2, 4), (8, 4)]
_CONFIGS = [("small", 2, 4, 512), ("repr", 8, 20, 6400)]
_CASES = [
    pytest.param(
        variant.values[0],
        variant.values[1],
        *config,
        tensor_kind,
        scenario,
        ttnn.bfloat16,
        marks=variant.marks,
        id=f"{variant.id}-{config[0]}-{tensor_kind}-{scenario}-bf16",
    )
    for mesh in _MESHES
    for variant in _mesh_variants(mesh)
    for config in _CONFIGS
    for tensor_kind in ("Q", "KV")
    for scenario in ("non_padded", "padded_partial")
]
_CASES.append(
    pytest.param(
        (2, 4), {}, "small", 2, 4, 512, "Q", "padded_partial", ttnn.bfloat8_b, id="2x4-small-Q-padded_partial-bfp8"
    )
)


@pytest.mark.parametrize(
    "mesh_device, device_params, config_name, num_heads_local, new_isl_tiles_per_dev, cache_tokens_per_dev, "
    "tensor_kind, scenario, input_dtype",
    _CASES,
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(0)
def test_rotary_embedding_indexed_multi_iteration_prefill(
    mesh_device,
    config_name,
    num_heads_local,
    new_isl_tiles_per_dev,
    cache_tokens_per_dev,
    tensor_kind,
    scenario,
    input_dtype,
    is_ci_env,
    is_ci_v2_env,
):
    """Multi-iteration prefill RoPE, for both MLA rope tensors.

    - tensor_kind="Q": multi-head input sharded on BOTH the TP axis (heads, like
      num_heads_local = num_heads // tp_factor in mla.py) and the SP axis (seq). Proves the op is
      TP-layout-agnostic -- the cos/sin offset depends only on the SP coordinate, and cos/sin are
      TP-replicated, so each device applies the right per-SP rope to whatever heads it holds.
    - tensor_kind="KV": single-head input, TP-replicated and SP-sharded (kv rope is reduced across
      TP before rotation in mla.py, so n_heads=1 and freq_per_head degenerates).

    - non_padded: two full-chunk iterations (chunk-aligned -> uniform per-device offset).
    - padded_partial: three iterations with whole-tile, non-zero pad offsets so the boundary chip's
      cos/sin read straddles a slab boundary (older-then-wrap), exactly as in the kv-cache op test.

    Each iteration rotates a random chunk on device and PCCs every (chip, row) against a torch RoPE
    reference applied at that row's true global position. Also asserts program-cache reuse, proving
    kv_actual_global is a runtime arg (not hashed). The additional BFP8 Q case uses the same BF16
    cos/sin and transformation matrix as the production path."""
    if (is_ci_env or is_ci_v2_env) and not (config_name == "small" and scenario == "padded_partial"):
        pytest.skip("CI runs only the small padded_partial case; the others are subsets of it")

    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    tp = mesh_device.shape[tp_axis]
    tile = ttnn.TILE_SIZE

    # Q: heads sharded across TP (n_heads = num_heads_local * tp), like mla.py tt_q_rope.
    # KV: single head, TP-replicated, like mla.py tt_kv_rope.
    if tensor_kind == "Q":
        n_heads = num_heads_local * tp
    else:
        n_heads = 1
    C = new_isl_tiles_per_dev * tile  # per-device chunk (tokens), fixed every iter
    chunk_global = C * sp

    if scenario == "non_padded":
        new_actual_isls = [chunk_global, chunk_global]
    else:  # padded_partial: whole-tile boundary_offset != 0; boundary chip read straddles slabs
        new_actual_isls = [(sp - 1) * C + tile, 2 * C, sp * C]
    cum_total = sum(new_actual_isls)
    cache_global = cache_tokens_per_dev * sp
    assert cum_total <= cache_global, f"valid tokens ({cum_total}) must fit the cache ({cache_global})"

    logger.info(
        f"tensor_kind={tensor_kind} dtype={input_dtype} n_heads={n_heads} sp={sp} tp={tp} chunk_local={C} "
        f"chunk_global={chunk_global} cache_global={cache_global}; "
        f"new_isl per iter={new_actual_isls} (cum_total={cum_total})"
    )

    torch.manual_seed(0)

    # Full cos/sin covering the whole cache, then block-cyclic-reorder keyed by the per-chip chunk
    # and SP-shard so each device's contiguous shard holds the rope values for every position it
    # will carry, in local-cache-row order.
    cos_full, sin_full = _make_cos_sin(cache_global, ROPE_HEAD_DIM)  # [1, 1, cache_global, head_dim]
    cos_re = block_cyclic_reorder(cos_full, C, sp, seq_dim=2)
    sin_re = block_cyclic_reorder(sin_full, C, sp, seq_dim=2)

    shard_dims = [None, None]
    shard_dims[sp_axis] = 2  # SP-shard the seq dim; replicate across TP
    from_torch_kwargs = dict(
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cos_tt = ttnn.from_torch(
        cos_re,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        **from_torch_kwargs,
    )
    sin_tt = ttnn.from_torch(
        sin_re,
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        **from_torch_kwargs,
    )
    trans_tt = ttnn.from_torch(
        get_rot_transformation_mat(),
        dtype=ttnn.bfloat16,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        **from_torch_kwargs,
    )

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2  # split the global chunk across SP devices (contiguous)
    if tensor_kind == "Q":
        input_shard_dims[tp_axis] = 1  # shard heads across TP (like mla.py); KV replicates instead

    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1

    mesh_device.enable_program_cache()
    entries_after_first = None

    kv_actual = 0
    for it, new_actual_isl in enumerate(new_actual_isls):
        positions = _rotated_chip_positions(kv_actual, sp, C)
        flat = [positions[c][r] for c in range(sp) for r in range(C)]  # chip-concat order, len chunk_global
        assert max(flat) < cache_global, f"position {max(flat)} exceeds cache ({cache_global})"
        logger.info(f"  iter {it}: kv_actual={kv_actual} new_isl={new_actual_isl} max_pos={max(flat)}")

        torch_input = torch.randn(1, n_heads, chunk_global, ROPE_HEAD_DIM, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(
            torch_input,
            dtype=input_dtype,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
            **from_torch_kwargs,
        )

        # kv_actual_global is a per-call scalar held in a common runtime arg and patched on cache hits,
        # so its value stays out of the program hash and successive chunks reuse one cached program.
        tt_out = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            tt_input,
            cos_tt,
            sin_tt,
            trans_tt,
            kv_actual_global=kv_actual,
            cluster_axis=sp_axis,
        )
        assert tt_out.dtype == input_dtype
        if entries_after_first is None:
            ttnn.synchronize_device(mesh_device)
            entries_after_first = mesh_device.num_program_cache_entries()

        out_host = ttnn.to_torch(
            tt_out,
            mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape),
        ).to(torch.bfloat16)[
            :, :n_heads, :, :
        ]  # Q: heads reassembled across TP (no-op slice); KV: drop the TP-replicated copies

        # Reference: rotate each chip-concat row by cos/sin at its true global position.
        cos_sel = cos_full[0, 0, flat, :].unsqueeze(0).unsqueeze(0)  # [1, 1, chunk_global, head_dim]
        sin_sel = sin_full[0, 0, flat, :].unsqueeze(0).unsqueeze(0)
        ref = (torch_input * cos_sel) + (rotate_half(torch_input, meta_style=True) * sin_sel)

        assert torch.isfinite(out_host).all()
        _, msg = assert_with_pcc(ref, out_host, 0.99)
        logger.info(f"  iter {it}: PCC {msg}")
        kv_actual += new_actual_isl

    ttnn.synchronize_device(mesh_device)

    # kv_actual_global is a runtime arg (not in the program hash), so every iteration must reuse the
    # program compiled on the first call.
    assert mesh_device.num_program_cache_entries() == entries_after_first, (
        f"op must reuse one cached program across iterations; entries grew from "
        f"{entries_after_first} to {mesh_device.num_program_cache_entries()}"
    )
    logger.info(f"program cache entries: {mesh_device.num_program_cache_entries()}")


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(0)
def test_rotary_embedding_indexed_metadata_matches_scalar(mesh_device):
    """The per-element-tensor (traceable) path and the scalar path must produce bit-identical outputs.

    Drives the traceable path from a 1-element uint32 DRAM tensor holding kv_actual_global (the reader
    reads its element [0] on-device), and compares the rotated output against the same call done via
    the original scalar kv_actual_global. Exact equality over chunk-0 and a mid-cache offset."""
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE

    n_heads = 1  # KV-rope shape (single head, SP-sharded)
    new_isl_tiles_per_dev = 4
    cache_tokens_per_dev = 512
    C = new_isl_tiles_per_dev * tile  # per-device chunk (tokens)
    chunk_global = C * sp
    cache_global = cache_tokens_per_dev * sp

    torch.manual_seed(0)
    cos_full, sin_full = _make_cos_sin(cache_global, ROPE_HEAD_DIM)
    cos_re = block_cyclic_reorder(cos_full, C, sp, seq_dim=2)
    sin_re = block_cyclic_reorder(sin_full, C, sp, seq_dim=2)

    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    from_torch_kwargs = dict(
        device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    cos_tt = ttnn.from_torch(
        cos_re,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        **from_torch_kwargs,
    )
    sin_tt = ttnn.from_torch(
        sin_re,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims),
        **from_torch_kwargs,
    )
    trans_tt = ttnn.from_torch(
        get_rot_transformation_mat(), mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device), **from_torch_kwargs
    )

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)

    # The traceable path reads kv_actual_global from element [0] of this 1-element uint32 DRAM tensor.
    def _make_scalar_tensor(value):
        return ttnn.from_torch(
            torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    mesh_device.enable_program_cache()
    # Two slab-aligned offsets (boundary_chip == 0) plus one NON-slab-aligned offset (C + one tile:
    # boundary_chip == 1 with a whole-tile boundary_offset), so the boundary chip's cos/sin read straddles
    # a slab — the hard indexing case for this op — is exercised through the metadata path too, not just
    # slab-aligned cases. kv_actual_global is a runtime arg (not hashed), so every case reuses the same
    # cached program regardless of alignment (asserted after the loop).
    cases = [0, chunk_global, C + tile]
    entries_after_first = None

    for kv_actual in cases:
        torch_input = torch.randn(1, n_heads, chunk_global, ROPE_HEAD_DIM, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(
            torch_input,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
            **from_torch_kwargs,
        )

        kv_t = _make_scalar_tensor(kv_actual)

        out_scalar = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            tt_input, cos_tt, sin_tt, trans_tt, kv_actual_global=kv_actual, cluster_axis=sp_axis
        )
        out_meta = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            tt_input, cos_tt, sin_tt, trans_tt, kv_actual_global=kv_t, cluster_axis=sp_axis
        )
        ttnn.synchronize_device(mesh_device)

        scalar_host = ttnn.to_torch(out_scalar, mesh_composer=composer).to(torch.float32)[:, :n_heads, :, :]
        meta_host = ttnn.to_torch(out_meta, mesh_composer=composer).to(torch.float32)[:, :n_heads, :, :]
        assert torch.equal(meta_host, scalar_host), (
            f"kv_actual={kv_actual}: per-element-tensor-path output differs from scalar-path "
            f"(max abs diff {(meta_host - scalar_host).abs().max().item()})"
        )
        logger.success(f"kv_actual={kv_actual}: per-element-tensor path == scalar path (bit-exact)")
        # After the first chunk both programs (scalar + metadata, distinct by metadata.has_value()) are
        # compiled; capture the count so we can assert no further growth across the remaining chunks.
        if entries_after_first is None:
            entries_after_first = mesh_device.num_program_cache_entries()
        ttnn.deallocate(kv_t)
        ttnn.deallocate(tt_input)

    # The whole point of this path: kv_actual_global is a runtime arg (metadata address patched on cache
    # hits), NOT part of the program hash, so successive chunks — including the non-slab-aligned one —
    # must reuse the one cached metadata program rather than compile a new one each time.
    assert mesh_device.num_program_cache_entries() == entries_after_first, (
        f"program cache grew across chunks — the scalar+metadata programs should each compile once and be "
        f"reused (kv_actual_global is a runtime arg, not hashed): {entries_after_first} -> "
        f"{mesh_device.num_program_cache_entries()}"
    )
    logger.info(f"program cache stable at {entries_after_first} entries across {len(cases)} chunks")


@pytest.mark.parametrize(
    "mesh_device, device_params", [*_mesh_variants((2, 2)), *_mesh_variants((2, 4))], indirect=True
)
def test_rotary_embedding_indexed_repeated_cache_hits(mesh_device):
    """Cache hits skip the run-arg update when tensor addresses and kv_actual_global repeat.

    Every output is checked against torch across: identical repeated calls, new input data at the same
    address, a changed scalar kv_actual_global, an input reallocated at a new address, the metadata path
    with its value changed in place, and a command list recorded after operands were replaced by new
    buffers at the same addresses (recording always updates)."""
    sp_axis = 0
    sp = mesh_device.shape[sp_axis]
    C = 4 * ttnn.TILE_SIZE  # per-chip chunk (tokens)
    chunk_global = C * sp
    cache_global = 512 * sp
    cos_full, sin_full = _make_cos_sin(cache_global, ROPE_HEAD_DIM)

    def upload(tensor, mesh_mapper):
        return ttnn.from_torch(
            tensor,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mesh_mapper,
        )

    shard_seq = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, None))
    cos_tt = upload(block_cyclic_reorder(cos_full, C, sp, seq_dim=2), shard_seq)
    sin_tt = upload(block_cyclic_reorder(sin_full, C, sp, seq_dim=2), shard_seq)
    trans_tt = upload(get_rot_transformation_mat(), ttnn.ReplicateTensorToMesh(mesh_device))
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=(2, 1), mesh_shape=mesh_device.shape)

    def host_value(value):
        return ttnn.from_torch(
            torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    def reference(torch_input, kv_actual):
        positions = _rotated_chip_positions(kv_actual, sp, C)
        flat = [positions[c][r] for c in range(sp) for r in range(C)]
        cos_sel = cos_full[0, 0, flat, :].unsqueeze(0).unsqueeze(0)
        sin_sel = sin_full[0, 0, flat, :].unsqueeze(0).unsqueeze(0)
        return (torch_input * cos_sel) + (rotate_half(torch_input, meta_style=True) * sin_sel)

    def check(tt_out, torch_input, kv_actual):
        out = ttnn.to_torch(tt_out, mesh_composer=composer)[:, :1]  # drop the TP-replicated copies
        assert_with_pcc(reference(torch_input, kv_actual), out, 0.99)

    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed

    def run(tt_input, torch_input, start, kv_actual):
        # Freeing the output lets the next call's output land at the same address, so the run args repeat.
        out = rope(tt_input, cos_tt, sin_tt, trans_tt, kv_actual_global=start, cluster_axis=sp_axis)
        check(out, torch_input, kv_actual)
        ttnn.deallocate(out)

    mesh_device.enable_program_cache()
    torch.manual_seed(0)
    inputs = [torch.randn(1, 1, chunk_global, ROPE_HEAD_DIM, dtype=torch.bfloat16) for _ in range(4)]
    kv_a, kv_b = 0, C + ttnn.TILE_SIZE  # slab-aligned, then a boundary chip straddling a slab
    tt_input = upload(inputs[0], shard_seq)

    run(tt_input, inputs[0], kv_a, kv_a)
    entries = mesh_device.num_program_cache_entries()
    run(tt_input, inputs[0], kv_a, kv_a)  # identical call
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(inputs[1], layout=ttnn.TILE_LAYOUT, mesh_mapper=shard_seq), tt_input
    )
    run(tt_input, inputs[1], kv_a, kv_a)  # same addresses, new input data
    run(tt_input, inputs[1], kv_b, kv_b)  # same addresses, new kv_actual_global
    run(tt_input, inputs[1], kv_a, kv_a)

    # Hold the freed range so the new input lands at a different address.
    blocker = upload(inputs[1], shard_seq)
    ttnn.deallocate(tt_input)
    tt_input = upload(inputs[2], shard_seq)
    run(tt_input, inputs[2], kv_a, kv_a)
    ttnn.deallocate(blocker)
    assert mesh_device.num_program_cache_entries() == entries

    metadata = ttnn.from_torch(
        torch.tensor([kv_a], dtype=torch.int64).reshape(1, 1, 1, 1),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    run(tt_input, inputs[2], metadata, kv_a)
    ttnn.copy_host_to_device_tensor(host_value(kv_b), metadata)
    run(tt_input, inputs[2], metadata, kv_b)  # same addresses; the device reads the new value

    # Replace the input with a new buffer at the same address, then record: the recorded bindings must name it.
    ttnn.deallocate(tt_input)
    tt_input = upload(inputs[3], shard_seq)
    builder = ttnn.CommandListBuilder(mesh_device)
    command_list = None
    try:
        with builder:
            out = rope(tt_input, cos_tt, sin_tt, trans_tt, kv_actual_global=metadata, cluster_axis=sp_axis)
        command_list = builder.build()
        ttnn.copy_host_to_device_tensor(host_value(kv_a), metadata)
        command_list.enqueue(check_dram_overlap=True)
        check(out, inputs[3], kv_a)
    finally:
        if command_list is not None:
            command_list.deallocate()
        builder.deallocate()


@pytest.mark.parametrize("mesh_device", [(2, 2), (2, 4)], ids=["2x2", "2x4"], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 2 * 1024 * 1024}], indirect=True)
@pytest.mark.parametrize("rotary_offset", [0, 32])
@pytest.mark.parametrize(
    "subshard, reuse_cos_sin, prefix_width",
    [(False, False, 0), (True, False, 0), (True, True, 0), (True, False, 512)],
    ids=["keys", "queries", "queries-reuse", "queries-concat"],
)
def test_rotary_embedding_indexed_partial(
    mesh_device, rotary_offset, subshard, reuse_cos_sin, prefix_width, expect_error
):
    """Partial RoPE matches slice/rotate/concat and copies other channels exactly on replay."""
    sp, tp = mesh_device.shape
    # Keep each TP query shard tile-aligned on both meshes.
    chunk_local, width, rotary_dim = 160 * tp, 128, 64
    chunk_global = chunk_local * sp
    capacity = 4 * chunk_global
    positions = torch.arange(capacity).float()
    frequencies = 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2).float() / rotary_dim))
    angles = torch.outer(positions, frequencies).repeat_interleave(2, dim=-1)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, None))

    def upload(x, mapper=mapper):
        return ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)

    cos = upload(block_cyclic_reorder(angles.cos().reshape(1, 1, capacity, rotary_dim), chunk_local, sp, seq_dim=2))
    sin = upload(block_cyclic_reorder(angles.sin().reshape(1, 1, capacity, rotary_dim), chunk_local, sp, seq_dim=2))
    trans = upload(get_rot_transformation_mat(), ttnn.ReplicateTensorToMesh(mesh_device))
    torch.manual_seed(56)
    num_heads = 4 if subshard else 1
    if reuse_cos_sin:
        grid = mesh_device.compute_with_storage_grid_size()
        seq_tiles = chunk_local // tp // 32
        num_cores = grid.x * grid.y
        if num_cores < seq_tiles:
            pytest.skip("Cos/sin reuse coverage requires one core per sequence tile row")
        # Two heads per core and one row per head force RELOAD_IMPL=0 with shared cos/sin.
        # On an 80-core grid this matches GLM's 32 heads and five local sequence tile rows.
        num_heads = 2 * (num_cores // seq_tiles)
    x = upload(torch.randn(1, num_heads, chunk_global, width, dtype=torch.bfloat16))
    if subshard:
        full = x
        x = ttnn.mesh_partition(x, dim=2, cluster_axis=1)
        ttnn.deallocate(full)
    local_rows = chunk_local // tp if subshard else chunk_local
    heads = x.shape[1]
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_device.shape, dims=(2, 1))
    input_host = ttnn.to_torch(x, mesh_composer=composer)
    metadata = ttnn.from_torch(
        torch.zeros(1, 1, 1, 1, dtype=torch.int64),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed
    opts = {"seq_subshard_axis": 1 if subshard else None}

    # Keep two buffers alive to exercise prefix address rebinding on cache hits.
    prefix_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(2, 1))
    host_prefixes = (
        [
            ttnn.from_torch(
                torch.randn(*input_host.shape[:-1], prefix_width, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=prefix_mapper,
            )
            for _ in range(2)
        ]
        if prefix_width
        else []
    )
    prefixes = [ttnn.to_device(t, mesh_device) for t in host_prefixes]

    def partial(start, prefix=None):
        return rope(
            x,
            cos,
            sin,
            trans,
            start,
            0,
            rotary_dim=rotary_dim,
            rotary_offset=rotary_offset,
            concat_prefix=prefix,
            **opts,
        )

    with expect_error(RuntimeError, "rotary"):
        rope(x, cos, sin, trans, 0, 0, rotary_dim=64, rotary_offset=16, **opts)
    with expect_error(RuntimeError, "rotary"):
        rope(x, cos, sin, trans, 0, 0, rotary_dim=64, rotary_offset=96, **opts)
    with expect_error(RuntimeError, "rotary"):
        rope(x, cos, sin, trans, 0, 0, rotary_dim=32, **opts)

    traced_prefix = prefixes[0] if prefixes else None
    warmed = partial(metadata, traced_prefix)
    ttnn.synchronize_device(mesh_device)
    ttnn.deallocate(warmed)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    out = partial(metadata, traced_prefix)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        entries = None
        for i, start in enumerate((0, chunk_global, chunk_local + 32, 2 * chunk_global + chunk_local - 32)):
            prefix = prefixes[i % 2] if prefixes else None
            if prefixes:
                ttnn.copy_host_to_device_tensor(host_prefixes[i % 2], prefix)
                prefix_host = ttnn.to_torch(prefix, mesh_composer=composer)
            pe = ttnn.slice(x, [0, 0, 0, rotary_offset], [1, heads, local_rows, rotary_offset + rotary_dim])
            expected = rope(pe, cos, sin, trans, start, 0, **opts)
            expected_host = ttnn.to_torch(expected, mesh_composer=composer)
            scalar = partial(start, prefix)
            scalar_host = ttnn.to_torch(scalar, mesh_composer=composer)
            for t in (pe, expected, scalar):
                ttnn.deallocate(t)
            host_start = ttnn.from_torch(
                torch.tensor([start], dtype=torch.int64).reshape(1, 1, 1, 1),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            ttnn.copy_host_to_device_tensor(host_start, metadata)
            if prefixes:
                ttnn.copy_host_to_device_tensor(host_prefixes[i % 2], traced_prefix)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            replay_host = ttnn.to_torch(out, mesh_composer=composer)
            if entries is None:
                entries = mesh_device.num_program_cache_entries()
            assert mesh_device.num_program_cache_entries() == entries
            for result in (scalar_host, replay_host):
                if prefixes:
                    assert torch.equal(prefix_host, result[..., :prefix_width])
                    result = result[..., prefix_width:]
                assert_with_pcc(expected_host, result[..., rotary_offset : rotary_offset + rotary_dim], 0.9999)
                assert torch.equal(input_host[..., :rotary_offset], result[..., :rotary_offset])
                assert torch.equal(
                    input_host[..., rotary_offset + rotary_dim :], result[..., rotary_offset + rotary_dim :]
                )
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(out)


@pytest.mark.parametrize("mesh_device", [(2, 2), (2, 4)], ids=["2x2", "2x4"], indirect=True)
@pytest.mark.parametrize("subshard", [False, True], ids=["keys", "queries"])
def test_indexer_deepseek_rope_fallback(mesh_device, subshard):
    """The unfused DeepSeek path preserves half-split rotary semantics and the nonrotary half."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
    from models.demos.deepseek_v3_d_p.tt.mla.rope import interleaved_perm_matrix

    sp, tp = mesh_device.shape
    # Keep each TP query shard tile-aligned on both meshes.
    rows, width = 160 * tp, 128
    capacity = 4 * rows * sp
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=mesh_device.shape, dims=(2, None))

    def upload(x, mapper=mapper):
        return ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper)

    cos, sin = _make_cos_sin(capacity, 64)
    rope = {
        "cos_matrix": upload(block_cyclic_reorder(cos, rows, sp, seq_dim=2)),
        "sin_matrix": upload(block_cyclic_reorder(sin, rows, sp, seq_dim=2)),
        "trans_matrix": upload(get_rot_transformation_mat(), ttnn.ReplicateTensorToMesh(mesh_device)),
    }
    perm = interleaved_perm_matrix(64).to(torch.bfloat16)
    indexer = SimpleNamespace(
        sp_axis=0,
        _index_rope_dim=64,
        index_args=SimpleNamespace(index_head_dim=width),
        _rope_perm=upload(perm, ttnn.ReplicateTensorToMesh(mesh_device)),
        hifi4_fp32_compute_kernel_config=ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        ),
    )
    torch.manual_seed(57)
    x_host = torch.randn(1, 4 if subshard else 1, rows * sp, width, dtype=torch.bfloat16)
    x = upload(x_host)
    if subshard:
        full = x
        x = ttnn.mesh_partition(full, dim=2, cluster_axis=1)
        ttnn.deallocate(full)
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=mesh_device.shape, dims=(2, 1))
    for start in (0, rows + 32, 2 * rows * sp):
        positions = torch.tensor(_rotated_chip_positions(start, sp, rows)).flatten()
        # Rotate in DeepSeek's half-split basis, then permute to the stored interleaved basis.
        pe = x_host[..., :64].float()
        cs = cos[0, 0, positions, ::2].float().repeat(1, 2)
        sn = sin[0, 0, positions, ::2].float().repeat(1, 2)
        rotated = (pe * cs + rotate_half(pe) * sn) @ perm.float()
        expected = torch.cat((rotated, x_host[..., 64:].float()), dim=-1)
        expected = torch.cat(
            [
                torch.cat(
                    [
                        expected[
                            :,
                            :,
                            s * rows
                            + (t * rows // tp if subshard else 0) : s * rows
                            + ((t + 1) * rows // tp if subshard else rows),
                        ]
                        for t in range(tp)
                    ],
                    dim=1,
                )
                for s in range(sp)
            ],
            dim=2,
        )
        for use_metadata in (False, True):
            meta = None
            if use_metadata:
                actual_start = ttnn.from_torch(
                    torch.tensor([start], dtype=torch.int64).reshape(1, 1, 1, 1),
                    device=mesh_device,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                )
                meta = (None, actual_start)
            out = TtIndexer._bc_rope_pe(
                indexer, x, rope, start, metadata=meta, seq_subshard_axis=1 if subshard else None
            )
            actual = ttnn.to_torch(out, mesh_composer=composer).float()
            assert_with_pcc(expected[..., :64], actual[..., :64], 0.9999)
            assert torch.equal(expected[..., 64:], actual[..., 64:])
            ttnn.deallocate(out)
            if use_metadata:
                ttnn.deallocate(actual_start)


@pytest.mark.parametrize("use_metadata", [False, True], ids=["scalar", "metadata"])
def test_rotary_embedding_indexed_padded_default(device, use_metadata, expect_error):
    """Omission and None preserve padded full-width RoPE, including both Python overloads."""
    device.enable_program_cache()
    torch.manual_seed(0)

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    source = torch.randn(1, 2, 32, 80, dtype=torch.bfloat16)
    cos = torch.randn(1, 1, 32, 80, dtype=torch.bfloat16)
    sin = torch.randn_like(cos)
    x, c, s = upload(source), upload(cos), upload(sin)
    trans = upload(get_rot_transformation_mat())
    start = 0
    if use_metadata:
        start = ttnn.from_torch(
            torch.zeros(1, 1, 1, 1, dtype=torch.int64),
            device=device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed
    # Compare to the same physical data with padding made explicit in the logical shape.
    padded = [upload(torch.nn.functional.pad(t, (0, 16))) for t in (source, cos, sin)]
    expected_out = rope(*padded, trans, start, 0, rotary_dim=96)
    expected = ttnn.to_torch(expected_out)[..., :80]
    ttnn.deallocate(expected_out)
    for options in ({}, {"rotary_dim": None}):
        out = rope(x, c, s, trans, start, 0, **options)
        actual = ttnn.to_torch(out)
        assert actual.shape == source.shape
        assert torch.equal(actual, expected)
        ttnn.deallocate(out)
    with expect_error(RuntimeError, "rotary region must fit"):
        rope(x, c, s, trans, start, 0, rotary_dim=96)


@pytest.mark.parametrize(
    "prefix_memory_config, rotary_offset", [(ttnn.DRAM_MEMORY_CONFIG, 0), (ttnn.L1_MEMORY_CONFIG, 32)]
)
def test_rotary_embedding_indexed_concat_prefix(device, prefix_memory_config, rotary_offset, expect_error):
    """The indexed writer must match a separate rotary plus concat, including mixed input memory configs."""
    torch.manual_seed(42)

    def upload(x, memory_config=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=memory_config
        )

    x = upload(torch.randn(1, 2, 32, 96, dtype=torch.bfloat16))
    prefix = upload(torch.randn(1, 2, 32, 512, dtype=torch.bfloat16), prefix_memory_config)
    cos = upload(torch.randn(1, 1, 32, 64, dtype=torch.bfloat16))
    sin = upload(torch.randn(1, 1, 32, 64, dtype=torch.bfloat16))
    trans = upload(get_rot_transformation_mat())
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed

    rotated = rope(x, cos, sin, trans, 0, 0, rotary_dim=64, rotary_offset=rotary_offset)
    expected = ttnn.concat([prefix, rotated], dim=-1)
    fused = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix, rotary_dim=64, rotary_offset=rotary_offset)
    assert torch.equal(ttnn.to_torch(fused), ttnn.to_torch(expected))
    if prefix_memory_config == ttnn.DRAM_MEMORY_CONFIG:
        transposed_prefix = ttnn.from_torch(
            torch.randn(1, 2, 32, 512, dtype=torch.bfloat16),
            device=device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile((32, 32), transpose_tile=True),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        with expect_error(RuntimeError, "ordinary face order"):
            rope(x, cos, sin, trans, 0, 0, concat_prefix=transposed_prefix, rotary_dim=64, rotary_offset=rotary_offset)


@pytest.mark.parametrize("padded_shape", [(1, 2, 64, 512), (1, 2, 32, 544)])
def test_rotary_embedding_indexed_concat_prefix_rejects_padding(device, padded_shape, expect_error):
    def upload(tensor):
        return ttnn.from_torch(tensor, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)

    x = upload(torch.randn(1, 2, 32, 64, dtype=torch.bfloat16))
    cos, sin = _make_cos_sin(32, 64)
    cos, sin, trans = upload(cos), upload(sin), upload(get_rot_transformation_mat())
    raw_prefix = upload(torch.randn(padded_shape, dtype=torch.bfloat16))
    prefix = ttnn.reshape(raw_prefix, (1, 2, 32, 512), padded_shape=padded_shape)
    assert tuple(prefix.shape) == (1, 2, 32, 512)
    assert tuple(prefix.padded_shape) == padded_shape
    message = "padded leading shape" if padded_shape[2] != 32 else "extra padding"
    with expect_error(RuntimeError, message):
        ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(x, cos, sin, trans, 0, 0, concat_prefix=prefix)


@pytest.mark.parametrize("cos_width, sin_width", [(33, 64), (64, 33), (33, 33)])
def test_rotary_embedding_indexed_logical_frequency_width(device, cos_width, sin_width, expect_error):
    """Explicit dimensions reject padded frequency columns even after warming the legacy program."""
    device.enable_program_cache()
    torch.manual_seed(0)

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    x = upload(torch.randn(1, 2, 32, 64))
    cos = upload(torch.ones(1, 1, 32, cos_width))
    sin = upload(torch.zeros(1, 1, 32, sin_width))
    trans = upload(get_rot_transformation_mat())
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed
    warmed = rope(x, cos, sin, trans, 0, 0)
    ttnn.deallocate(warmed)
    with expect_error(RuntimeError, "rotary_dim must match logical cos and sin head dims"):
        rope(x, cos, sin, trans, 0, 0, rotary_dim=64)


@pytest.mark.parametrize("rows", [32, 96], ids=["one_tile_row", "three_tile_rows"])
@pytest.mark.parametrize("prefix_width", [512, 192], ids=["prefix512", "prefix192"])
def test_rotary_embedding_indexed_row_major_output(device, rows, prefix_width, expect_error):
    """row_major_output writes [concat_prefix | rotated] row-major: the same values as the tiled fused output."""
    torch.manual_seed(7)

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    heads = 2
    x = upload(torch.randn(1, heads, rows, ROPE_HEAD_DIM, dtype=torch.bfloat16))
    prefix = upload(torch.randn(1, heads, rows, prefix_width, dtype=torch.bfloat16))
    cos, sin = _make_cos_sin(rows, ROPE_HEAD_DIM)
    cos, sin, trans = upload(cos), upload(sin), upload(get_rot_transformation_mat())
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed

    tiled = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix)
    row_major = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix, row_major_output=True)
    assert row_major.layout == ttnn.ROW_MAJOR_LAYOUT
    assert tuple(row_major.shape) == (1, heads, rows, prefix_width + ROPE_HEAD_DIM)
    assert torch.equal(ttnn.to_torch(row_major), ttnn.to_torch(tiled))

    with expect_error(RuntimeError, "row_major_output needs"):
        rope(x, cos, sin, trans, 0, 0, row_major_output=True)  # no concat_prefix


def test_rotary_embedding_indexed_row_major_output_whole_seq_per_core(device):
    """One batch per core puts all 3 tile rows of a head on one core, where compute waits for every row's sin/cos
    before it takes any prefix: the prefix buffer must hold all 3 rows."""
    torch.manual_seed(7)

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    grid = device.compute_with_storage_grid_size()
    batch, heads, rows, prefix_width = grid.x * grid.y, 2, 96, 512
    x = upload(torch.randn(batch, heads, rows, ROPE_HEAD_DIM, dtype=torch.bfloat16))
    prefix = upload(torch.randn(batch, heads, rows, prefix_width, dtype=torch.bfloat16))
    cos, sin = _make_cos_sin(rows, ROPE_HEAD_DIM)
    cos, sin, trans = upload(cos), upload(sin), upload(get_rot_transformation_mat())
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed

    tiled = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix)
    row_major = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix, row_major_output=True)
    assert torch.equal(ttnn.to_torch(row_major), ttnn.to_torch(tiled))


def test_rotary_embedding_indexed_row_major_output_wide_prefix_one_core(device):
    """On one core (sub_core_grids) 2 heads x 4 tile rows are 8 rows a core, few enough to hold every row's sin/cos,
    but holding every row's 3584-wide prefix as well needs more L1 than the core has: the op streams them instead."""
    torch.manual_seed(7)

    def upload(x):
        return ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    heads, rows, prefix_width = 2, 128, 3584
    x = upload(torch.randn(1, heads, rows, ROPE_HEAD_DIM, dtype=torch.bfloat16))
    prefix = upload(torch.randn(1, heads, rows, prefix_width, dtype=torch.bfloat16))
    cos, sin = _make_cos_sin(rows, ROPE_HEAD_DIM)
    cos, sin, trans = upload(cos), upload(sin), upload(get_rot_transformation_mat())
    rope = ttnn.experimental.deepseek_prefill.rotary_embedding_indexed

    tiled = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix)
    one_core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    row_major = rope(x, cos, sin, trans, 0, 0, concat_prefix=prefix, row_major_output=True, sub_core_grids=one_core)
    assert torch.equal(ttnn.to_torch(row_major), ttnn.to_torch(tiled))


def test_rotary_embedding_indexed_grouped_heads(device, expect_error):
    """Split and merge heads while rotating the tail. Every tile row crosses the grouping boundary."""
    torch.manual_seed(123)
    device.enable_program_cache()

    def upload(x):
        return ttnn.from_torch(x.contiguous(), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    def pack(x, size):
        batch, heads, rows, width = x.shape
        return x.view(batch, heads // size, size, rows, width).transpose(2, 3).flatten(3)

    cos = upload(torch.randn(1, 1, 64, 64))
    sin = upload(torch.randn(1, 1, 64, 64))
    transform = upload(get_rot_transformation_mat())

    def rotate(x, **kwargs):
        return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            x, cos, sin, transform, 0, 0, rotary_offset=32, rotary_dim=64, **kwargs
        )

    for iteration in range(2):
        x = torch.randn(1, 6, 64, 96)
        expected = ttnn.to_torch(rotate(upload(x)))
        for src, dst in ((6, 1), (1, 3), (2, 3), (2, 1)):
            output = rotate(upload(pack(x, src)), input_heads_per_group=src, output_heads_per_group=dst)
            assert torch.equal(ttnn.to_torch(output), pack(expected, dst))
        entries = device.num_program_cache_entries()
        if iteration == 0:
            warmed = entries
        else:
            assert entries == warmed

    plain = upload(x)
    with expect_error(RuntimeError, "heads per group must be positive"):
        rotate(plain, input_heads_per_group=0)
    with expect_error(RuntimeError, "tile-aligned head width"):
        rotate(plain, input_heads_per_group=2)
    with expect_error(RuntimeError, "output groups must contain whole heads"):
        rotate(plain, output_heads_per_group=4)
    with expect_error(RuntimeError, "rotary region must fit"):
        rotate(plain, input_heads_per_group=3)
    with expect_error(RuntimeError, "head grouping requires no external prefix"):
        rotate(plain, output_heads_per_group=2, concat_prefix=plain)


@pytest.mark.skipif(not is_blackhole(), reason="Blackhole grouped row-major conversion")
def test_rotary_embedding_indexed_grouped_rows(device, expect_error):
    """Use ordinary rotation and explicit layout changes as the reference on both sides of SDPA."""
    torch.manual_seed(23)

    def upload(x, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), device=device, dtype=ttnn.bfloat16, layout=layout)

    cos = upload(torch.randn(1, 1, 64, 64))
    sin = upload(torch.randn(1, 1, 64, 64))
    transform = upload(get_rot_transformation_mat())

    def rotate(tensor, **kwargs):
        return ttnn.experimental.deepseek_prefill.rotary_embedding_indexed(
            tensor, cos, sin, transform, 0, 0, rotary_dim=64, rotary_offset=448, **kwargs
        )

    for _ in range(2):
        x = torch.randn(1, 4, 64, 512)
        expected = rotate(upload(x))
        window_rows = rotate(upload(x), row_major_output=True)
        assert window_rows.layout == ttnn.ROW_MAJOR_LAYOUT
        assert torch.equal(ttnn.to_torch(window_rows), ttnn.to_torch(expected))
        packed = upload(x.transpose(1, 2).reshape(1, 1, 64, -1))
        q = rotate(packed, input_heads_per_group=4, row_major_output=True)
        assert q.layout == ttnn.ROW_MAJOR_LAYOUT
        assert torch.equal(ttnn.to_torch(q), ttnn.to_torch(expected))

        rows = upload(x, ttnn.ROW_MAJOR_LAYOUT)
        grouped = ttnn.to_torch(expected).view(1, 2, 2, 64, 512).transpose(2, 3).flatten(3)
        for pack in (False, True):
            y = rotate(rows, output_heads_per_group=2, pack_bfp8=pack)
            assert y.layout == ttnn.TILE_LAYOUT
            ref = ttnn.typecast(upload(grouped), ttnn.bfloat8_b) if pack else upload(grouped)
            assert y.dtype == ref.dtype and torch.equal(ttnn.to_torch(y), ttnn.to_torch(ref))

    with expect_error(RuntimeError, "requires Blackhole BF16 head grouping"):
        rotate(rows)
    with expect_error(RuntimeError, "Only TILE layout is supported for BFLOAT8_B dtype"):
        rotate(packed, input_heads_per_group=4, row_major_output=True, pack_bfp8=True)
