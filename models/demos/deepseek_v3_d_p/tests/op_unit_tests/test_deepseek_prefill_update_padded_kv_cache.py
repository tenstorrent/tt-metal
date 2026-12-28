# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Device test for ttnn.experimental.deepseek_prefill.update_padded_kv_cache.

The op writes a per-chip input slab into a KV cache at a per-device start offset
derived from a single global token count `kv_actual_global`. When that count is
chunk-aligned every device writes at the same local offset; otherwise devices
around the boundary write at different offsets so new tokens overwrite the prior
cache's trailing pad cells before spilling into the next slab.
"""

from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import detect_num_devices
from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import dispatch_grids
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import (
    NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK,
    MlaKvCacheFormat,
    create_sequence_cache_mesh_composer,
    init_kvpe_cache,
    init_mla_kv_cache,
    is_tp_deduped_kv_cache,
    striped_cache_to_host,
)
from models.demos.deepseek_v3_d_p.utils.kv_folds import BFP4_GROUP, FOLDED_KEY_LIMIT, INDEX_KEY_DIM

# MLA KVPE head dim (kv_lora_rank=512 + qk_rope_head_dim=64). The op is a pure page copy, so a
# gathered cache slot must byte-match the input we sent (read back through the same dtype
# encode/decode) -- the tests assert exact equality, not PCC.
KVPE_HEAD_DIM = 576


# (cache dtype, layout). bfloat8_b/bfloat4_b are block-float (TILE only); fp8_e4m3 is ROW_MAJOR only
# (Blackhole); bf16 covers the row-major page math in a lossless dtype. The tests assert bit-exact
# equality against the input read back, so no per-dtype tolerance is needed. Every case drives the
# per-element-tensor (metadata) path via the _update_kv helper below -- it is layout-agnostic, since the
# writer's page-row unit is a compile arg (TILE_HEIGHT for TILE, 1 for ROW_MAJOR).
DTYPE_LAYOUT_CASES = [
    (ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
    (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    (ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT),
]
DTYPE_LAYOUT_IDS = ["bfp8_tile", "bf16_rm", "fp8_rm"]


def _make_input(torch_chunk, dtype, layout, mesh_device, mesh_mapper):
    """Build a device input tensor. fp8_e4m3 cannot be constructed through the mesh-mapper path
    (it forces TILE), so build bf16 and typecast on device — typecast preserves ROW_MAJOR."""
    if dtype == ttnn.fp8_e4m3:
        tt = ttnn.from_torch(
            torch_chunk,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=layout,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mesh_mapper,
        )
        return ttnn.typecast(tt, ttnn.fp8_e4m3)
    return ttnn.from_torch(
        torch_chunk,
        device=mesh_device,
        dtype=dtype,
        layout=layout,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mesh_mapper,
    )


@pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param(
            (1, 1), marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 1), topology="mesh-1x1"), id="1x1"
        ),
    ],
    indirect=True,
)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_scaled_fp8_packed_row(mesh_device):
    """The update op preserves the complete 656-byte mixed-format row as one FP8-typed stream."""
    if not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")

    head_dim = 656
    num_users, num_layers = 1, 2
    cache_tokens = 64
    chunk_tokens = 32
    sparse_cache = init_mla_kv_cache(
        cache_format=MlaKvCacheFormat.SCALED_FP8,
        hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
        mesh_device=mesh_device,
        seq_len=cache_tokens,
        mesh_shape=list(mesh_device.shape),
        sp_axis=0,
        num_kvpe_cache_layers=num_layers,
        num_users=num_users,
    )
    cache = sparse_cache.storage

    torch.manual_seed(17)
    source = torch.randn(1, 1, chunk_tokens, head_dim, dtype=torch.bfloat16)
    tt_input = _make_input(
        source,
        ttnn.fp8_e4m3,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh_device,
        ttnn.ReplicateTensorToMesh(mesh_device),
    )
    expected = ttnn.to_torch(tt_input, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).reshape(
        chunk_tokens, head_dim
    )

    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache,
        tt_input,
        slot_idx=0,
        layer_idx=1,
        num_layers=num_layers,
        kv_actual_global=0,
        cluster_axis=0,
    )
    result = ttnn.to_torch(cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).reshape(
        num_users * num_layers, 1, cache_tokens, head_dim
    )

    assert torch.equal(result[1, 0, :chunk_tokens], expected)
    assert torch.count_nonzero(result[0].float()) == 0
    assert torch.count_nonzero(result[1, 0, chunk_tokens:].float()) == 0


@pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param(
            (1, 1), marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 1), topology="mesh-1x1"), id="1x1"
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES, ids=DTYPE_LAYOUT_IDS)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_single_device(mesh_device, dtype, layout):
    """Single-chip (1x1 mesh, sp=1) coverage that runs on a one-card box, so the op's per-dtype/layout
    copy can be validated without a 4-32 chip mesh. Uses the production init_kvpe_cache (ND-sharded);
    its DRAM-bank count is now device-derived, so it runs on harvested parts (e.g. 7 banks) too.

    sp=1 degenerates the per-chip offset math (boundary_chip=0, one slab == whole cache), so this is a
    plain per-slot KV fill: write a chunk-aligned slab per (user, layer) at offset 0.

    The op is a pure byte copy, so we assert bit-EXACT equality (not PCC) against the data we actually
    sent — i.e. the input read back, which has already been through the same dtype encode/decode. This
    isolates the op: any dtype quantization is identical on both sides, so a perfect copy is exactly
    equal. (Comparing against the original bf16 reference would instead measure the bfp8/fp8 round-trip.)"""
    if dtype == ttnn.fp8_e4m3 and not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    sp_axis = 0
    sp = mesh_device.shape[sp_axis]  # == 1
    tile = ttnn.TILE_SIZE

    num_users, num_layers = 2, 2
    chunk_local = 4 * tile  # 128 tokens/dev
    new_isl_global = chunk_local * sp
    cache_tokens = 512
    cache_global = cache_tokens * sp

    torch.manual_seed(0)
    sent = {
        (u, l): torch.randn(new_isl_global, KVPE_HEAD_DIM, dtype=torch.bfloat16)
        for u in range(num_users)
        for l in range(num_layers)
    }

    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_global,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_users * num_layers,
        dtype=dtype,
        layout=layout,
    )

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2  # at sp=1 this keeps the whole chunk on the one chip

    mesh_device.enable_program_cache()

    # Capture each input read back to host (decoded the same way the cache will be) as the exact
    # reference for the bytes the op should copy.
    expected = {}
    for u in range(num_users):
        for l in range(num_layers):
            tt_input = _make_input(
                sent[(u, l)].reshape(1, 1, new_isl_global, KVPE_HEAD_DIM),
                dtype,
                layout,
                mesh_device,
                ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
            )
            expected[(u, l)] = (
                ttnn.to_torch(tt_input, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))
                .to(torch.bfloat16)
                .reshape(new_isl_global, KVPE_HEAD_DIM)
            )
            _update_kv(
                kv_cache,
                tt_input,
                slot_idx=u,
                kv_actual_global=0,
                layer_idx=l,
                num_layers=num_layers,
                cluster_axis=sp_axis,
                layout=layout,
                mesh_device=mesh_device,
            )

    ttnn.synchronize_device(mesh_device)

    # NOTE: the op's program-cache-reuse contract (one program per layer) is asserted by the
    # multi-device tests; skipped here since the single-device from_torch/typecast path spins up
    # auxiliary device programs (tilize / layout conversion) that would inflate the count.
    cache_host = ttnn.to_torch(kv_cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).to(torch.bfloat16)
    # ConcatMeshToTensor on a 1x1 mesh stacks the single shard on dim 0; recover [slots, 1, seq, head].
    cache_host = cache_host.reshape(num_users * num_layers, 1, cache_tokens, KVPE_HEAD_DIM)

    for u in range(num_users):
        for l in range(num_layers):
            batch_idx = u * num_layers + l
            written = cache_host[batch_idx, 0, :chunk_local, :]
            assert torch.equal(written, expected[(u, l)]), (
                f"[{dtype}] user {u} layer {l}: cache slot does not byte-match the input sent "
                f"(max abs diff {(written.float() - expected[(u, l)].float()).abs().max().item()})"
            )
            logger.info(f"  [{dtype}] user {u} layer {l}: exact match")


def _make_scalar_tensor(mesh_device, value):
    """Build one 1-element uint32 DRAM tensor ([1,1,1,1], ROW_MAJOR), replicated across the mesh.
    The op's per-element-tensor (traceable) path reads element [0] of one such tensor for slot_idx
    and another for kv_actual_global on-device (no host scalars)."""
    payload = torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)
    return ttnn.from_torch(
        payload,
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _make_meta_tensors(mesh_device, kv_actual_global, slot_idx):
    """Build the two per-element tensors (slot_idx, kv_actual_global) the traceable path consumes."""
    return _make_scalar_tensor(mesh_device, slot_idx), _make_scalar_tensor(mesh_device, kv_actual_global)


def _update_kv(
    kv_cache, tt_input, *, slot_idx, kv_actual_global, layer_idx, num_layers, cluster_axis, layout, mesh_device
):
    """Drive update_padded_kv_cache through the per-element-tensor (metadata) path, which is the path
    this PR adds and the one traced prefill uses. It is layout-agnostic (the writer's page-row unit is
    a compile arg: TILE_HEIGHT for TILE, 1 for ROW_MAJOR), so every dtype/layout case runs on it. The
    scalar path is covered against it by test_update_padded_kv_cache_metadata_matches_scalar."""
    del layout  # both layouts drive the same (metadata) path; kept for call-site readability
    slot_t, kv_t = _make_meta_tensors(mesh_device, kv_actual_global=kv_actual_global, slot_idx=slot_idx)
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        kv_cache, tt_input, slot_t, kv_t, layer_idx=layer_idx, num_layers=num_layers, cluster_axis=cluster_axis
    )
    ttnn.deallocate(slot_t)
    ttnn.deallocate(kv_t)


def _full_mesh_update_cases():
    num_devices = detect_num_devices()
    mesh = {4: (2, 2), 8: (2, 4), 32: (8, 4)}.get(num_devices)
    if mesh is None:
        return [
            pytest.param(
                (1, max(num_devices, 1)),
                marks=pytest.mark.skip(reason=f"no supported 2D full-mesh case for {num_devices} devices"),
                id=f"unsupported-{num_devices}dev",
            )
        ]
    return [pytest.param(mesh, id=f"{mesh[0]}x{mesh[1]}")]


def _stamp_full_mesh_sequence_topology(tensor, mesh_device):
    full_shape = ttnn.MeshShape(mesh_device.shape[0], mesh_device.shape[1])
    coords = [
        ttnn.MeshCoordinate([coord[i] for i in range(coord.dims())]) for coord in ttnn.MeshCoordinateRange(full_shape)
    ]
    tensor.update_tensor_topology(
        ttnn.TensorTopology(full_shape, [ttnn.PlacementShard(2), ttnn.PlacementShard(2)], coords)
    )


@pytest.mark.parametrize("mesh_device", _full_mesh_update_cases(), indirect=True)
@pytest.mark.parametrize("use_metadata_tensor", [False, True], ids=["scalar", "metadata"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_full_mesh_rotated(mesh_device, use_metadata_tensor):
    """A rotated write preserves canonical row-major sequence order across the complete 2D mesh."""
    if not is_blackhole():
        pytest.skip("full-mesh cache update coverage is currently Blackhole-only")

    mesh_factor = mesh_device.get_num_devices()
    tile = ttnn.TILE_SIZE
    chunk_local = 2 * tile
    chunk_global = mesh_factor * chunk_local
    cache_tokens_local = 4 * chunk_local
    cache_global = mesh_factor * cache_tokens_local
    actual_start = chunk_local + tile  # chip 1, one tile into its local slab

    cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_global,
        mesh_shape=list(mesh_device.shape),
        sp_axis=0,
        num_kvpe_cache_layers=1,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        full_mesh=True,
    )
    torch.manual_seed(31)
    source = torch.randn(1, 1, chunk_global, KVPE_HEAD_DIM, dtype=torch.bfloat16)
    tt_input = _make_input(
        source,
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh_device,
        ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )
    _stamp_full_mesh_sequence_topology(tt_input, mesh_device)

    if use_metadata_tensor:
        slot_t, kv_t = _make_meta_tensors(mesh_device, kv_actual_global=actual_start, slot_idx=0)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, tt_input, slot_t, kv_t, layer_idx=0, num_layers=1, cluster_axis=None
        )
        ttnn.deallocate(slot_t)
        ttnn.deallocate(kv_t)
    else:
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache,
            tt_input,
            slot_idx=0,
            layer_idx=0,
            num_layers=1,
            kv_actual_global=actual_start,
            cluster_axis=None,
        )
    ttnn.synchronize_device(mesh_device)

    composer = create_sequence_cache_mesh_composer(mesh_device, full_mesh=True)
    input_host = ttnn.to_torch(tt_input, mesh_composer=composer).to(torch.bfloat16)[0, 0]
    expected = torch.zeros(cache_global, KVPE_HEAD_DIM, dtype=torch.bfloat16)
    boundary_slab = actual_start // chunk_global
    boundary_chip = (actual_start // chunk_local) % mesh_factor
    boundary_offset = actual_start % chunk_local
    for chip in range(mesh_factor):
        if chip < boundary_chip:
            local_start = (boundary_slab + 1) * chunk_local
        elif chip == boundary_chip:
            local_start = boundary_slab * chunk_local + boundary_offset
        else:
            local_start = boundary_slab * chunk_local
        cache_start = chip * cache_tokens_local + local_start
        input_start = chip * chunk_local
        expected[cache_start : cache_start + chunk_local] = input_host[input_start : input_start + chunk_local]

    cache_host = ttnn.to_torch(cache, mesh_composer=composer).to(torch.bfloat16)[0, 0]
    assert torch.equal(cache_host, expected)


@pytest.mark.parametrize("mesh_device", _full_mesh_update_cases(), indirect=True)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_full_mesh_rejects_axis_topology(mesh_device, expect_error):
    """cluster_axis=None rejects the legacy cache topology instead of silently mis-addressing it."""
    if not is_blackhole():
        pytest.skip("full-mesh cache update coverage is currently Blackhole-only")

    mesh_factor = mesh_device.get_num_devices()
    chunk_local = 2 * ttnn.TILE_SIZE
    input_global = mesh_factor * chunk_local
    input_tensor = _make_input(
        torch.zeros(1, 1, input_global, KVPE_HEAD_DIM, dtype=torch.bfloat16),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        mesh_device,
        ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )
    _stamp_full_mesh_sequence_topology(input_tensor, mesh_device)
    axis_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=input_global * 4,
        mesh_shape=list(mesh_device.shape),
        sp_axis=0,
        num_kvpe_cache_layers=1,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )

    with expect_error(RuntimeError, "cluster_axis=None requires cache and input"):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            axis_cache,
            input_tensor,
            slot_idx=0,
            layer_idx=0,
            num_layers=1,
            kv_actual_global=0,
            cluster_axis=None,
        )


@pytest.mark.parametrize(
    "mesh_device, device_params, sp_axis",
    [
        pytest.param(
            (1, 4),
            torus_x_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 4), topology="ring"),
            id="torus-x-1x4",
        ),
        pytest.param(
            (2, 4),
            fabric2d_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="fabric2d-2x4",
        ),
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        # One 4x4 prefill stage (a Galaxy tray half): the cache's sequence is split over mesh axis 0.
        pytest.param(
            (4, 4),
            torus_x_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
        pytest.param(
            (4, 4),
            torus_xy_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES, ids=DTYPE_LAYOUT_IDS)
@pytest.mark.parametrize(
    "config_name, num_users, num_layers, new_isl_tiles_per_dev, cache_tokens_per_dev",
    [
        ("small", 2, 3, 4, 512),  # small: 2 users x 3 layers, 4-tile chunk/dev, ~1k cache
        ("repr", 2, 3, 20, 6400),  # representative: 5k new isl + 50k cache on 8x4 (per-dev scaled)
    ],
    ids=["small", "repr"],
)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_single_iteration_prefill(
    mesh_device,
    device_params,
    sp_axis,
    config_name,
    num_users,
    num_layers,
    new_isl_tiles_per_dev,
    cache_tokens_per_dev,
    dtype,
    layout,
    is_ci_env,
    is_ci_v2_env,
):
    """Single-iteration (non-padded) prefill: write one chunk-aligned slab per (user, layer)
    at offset 0, gather the whole cache, and assert each slot's valid data byte-matches what was sent.

    The op is a pure copy, so the reference is the input read back (already through the same dtype
    encode/decode), and the check is bit-EXACT equality -- not PCC against the bf16 source, which would
    only measure the bfp8/fp8 round-trip rather than the op."""
    if dtype == ttnn.fp8_e4m3 and not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    if is_ci_env or is_ci_v2_env:
        pytest.skip("CI runs only the small padded_partial case (multi-iteration); this is a subset of it")
    tp_axis = 1 - sp_axis
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE

    chunk_local = new_isl_tiles_per_dev * tile  # per-device new tokens
    new_isl_global = chunk_local * sp  # one global chunk = slab 0
    cache_global = cache_tokens_per_dev * sp

    torch.manual_seed(0)
    # Reference new tokens per (user, layer), in natural global order.
    sent = {
        (u, l): torch.randn(new_isl_global, KVPE_HEAD_DIM, dtype=torch.bfloat16)
        for u in range(num_users)
        for l in range(num_layers)
    }

    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_global,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_users * num_layers,
        dtype=dtype,
        layout=layout,
    )

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2  # split the chunk across sp devices

    # Composer to read a tensor back in natural order: concat sp shards on the seq dim, take one
    # tp-replicated copy. Used both for the cache gather and to recover each input we sent.
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)

    mesh_device.enable_program_cache()
    # init_kvpe_cache zeros the cache on device (DRAMZeroFill), which registers its own one-time
    # program; snapshot the post-init count so the assert below measures only what the OP adds.
    entries_after_init = mesh_device.num_program_cache_entries()

    expected = {}
    for u in range(num_users):
        for l in range(num_layers):
            tt_input = _make_input(
                sent[(u, l)].reshape(1, 1, new_isl_global, KVPE_HEAD_DIM),
                dtype,
                layout,
                mesh_device,
                ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
            )
            # Exact reference: the input read back in natural order (same encode/decode as the cache).
            expected[(u, l)] = ttnn.to_torch(tt_input, mesh_composer=composer).to(torch.bfloat16)[0, 0]
            _update_kv(
                kv_cache,
                tt_input,
                slot_idx=u,
                kv_actual_global=0,
                layer_idx=l,
                num_layers=num_layers,
                cluster_axis=sp_axis,
                layout=layout,
                mesh_device=mesh_device,
            )

    ttnn.synchronize_device(mesh_device)

    # slot_idx and kv_actual_global are device tensors (not in the program hash) and layer_idx is
    # hashed, so exactly one cached program per layer is reused across all users — the op adds
    # num_layers entries on top of init's fixed overhead (entries_after_init). Skip for fp8: its
    # tensors are built via ttnn.typecast, which adds its own cached programs and pollutes the global
    # count. The op's per-layer reuse is already covered by the bf16/bfp8 cases.
    if dtype != ttnn.fp8_e4m3:
        assert mesh_device.num_program_cache_entries() == entries_after_init + num_layers, (
            f"op must reuse one cached program per layer across users; expected "
            f"{entries_after_init + num_layers} entries, got {mesh_device.num_program_cache_entries()}"
        )

    # Gather the cache the same way (concat sp shards on seq, one tp copy).
    cache_host = ttnn.to_torch(kv_cache, mesh_composer=composer).to(torch.bfloat16)
    cache_host = cache_host[:, :1, :, :]  # [users*layers, 1, cache_global, KVPE_HEAD_DIM]

    for u in range(num_users):
        for l in range(num_layers):
            batch_idx = u * num_layers + l
            # Each chip's slab-0 prefix [0:chunk_local] holds its share of the chunk;
            # concat across chips to rebuild natural global order.
            written = torch.cat(
                [
                    cache_host[batch_idx, 0, c * cache_tokens_per_dev : c * cache_tokens_per_dev + chunk_local, :]
                    for c in range(sp)
                ],
                dim=0,
            )
            assert torch.equal(written, expected[(u, l)]), (
                f"user {u} layer {l}: cache valid data does not byte-match the input sent "
                f"(max abs diff {(written.float() - expected[(u, l)].float()).abs().max().item()})"
            )
            logger.info(f"  user {u} layer {l}: exact match")

    logger.info(f"program cache entries: {mesh_device.num_program_cache_entries()}")


@pytest.mark.parametrize(
    "mesh_device, device_params, sp_axis",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
        # One 4x4 prefill stage (a Galaxy tray half), SP on mesh axis 0: chip (s, t) holds stripe s*tp + t,
        # the cache's row-major order.
        pytest.param(
            (4, 4),
            torus_x_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
        pytest.param(
            (4, 4),
            torus_xy_device_params(),
            0,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("cores", ["all", "sub_core_grids"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_tp_deduped_round_trip(mesh_device, device_params, sp_axis, cores):
    """KV dedup round trip: write consecutive chunks of known tokens into a TP-deduped cache with
    update_padded_kv_cache(tp_axis=...), read it back through striped_cache_to_host, undo the block-cyclic
    layout, and require every written row at its natural position, bit-exact. Writer and host reader then
    agree on the stripe order; test_mla_chunked_prefill's tp_sharded rows check
    ring_mla's split-KV reads against the same writer. Also on a given set of cores (sub_core_grids: an offset
    set of two ranges)."""
    tp_axis = 1 - sp_axis
    sub_core_grids = (
        ttnn.CoreRangeSet([ttnn.CoreRange((1, 0), (3, 1)), ttnn.CoreRange((5, 5), (6, 5))])
        if cores == "sub_core_grids"
        else None
    )
    sp, tp = mesh_device.shape[sp_axis], mesh_device.shape[tp_axis]
    num_users, num_layers, num_chunks = 2, 2, 3
    # Each SP chip takes chunk_local tokens of a chunk and keeps 1/tp of them, so a stripe's run is
    # chunk_local / tp rows: two tiles here.
    chunk_local = 2 * ttnn.TILE_SIZE * tp
    chunk_global = chunk_local * sp
    seq_len_cache = chunk_global * (num_chunks + 1)

    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=seq_len_cache,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_users * num_layers,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        tp_axis=tp_axis,
    )
    assert is_tp_deduped_kv_cache(kv_cache, tuple(mesh_device.shape))

    shard_dims = [None, None]
    shard_dims[sp_axis] = 2  # the chunk split over SP, replicated over TP, as MLA's kvpe output is
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)
    concat_dims = [None, None]
    concat_dims[sp_axis], concat_dims[tp_axis] = 2, 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)

    torch.manual_seed(0)
    expected = {}
    for u in range(num_users):
        for l in range(num_layers):
            written = []
            for c in range(num_chunks):
                chunk = torch.randn(1, 1, chunk_global, KVPE_HEAD_DIM, dtype=torch.bfloat16)
                tt_input = _make_input(chunk, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh_device, mapper)
                # The reference is the input read back, through the same bfp8 encode the cache applies.
                written.append(ttnn.to_torch(tt_input, mesh_composer=composer).to(torch.bfloat16)[0, 0])
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    kv_cache,
                    tt_input,
                    slot_idx=u,
                    layer_idx=l,
                    num_layers=num_layers,
                    kv_actual_global=c * chunk_global,
                    cluster_axis=sp_axis,
                    tp_axis=tp_axis,
                    sub_core_grids=sub_core_grids,
                )
                ttnn.deallocate(tt_input)
            expected[(u, l)] = torch.cat(written, dim=0)
    ttnn.synchronize_device(mesh_device)

    # Stripe order (chip (s, t) -> stripe s*tp + t), then block-cyclic over sp*tp stripes to natural order.
    stripes = striped_cache_to_host(kv_cache, mesh_device, sp_axis).to(torch.bfloat16)
    natural = torch.empty_like(stripes)
    natural[:, blockcyclic_positions(sp * tp, chunk_global, seq_len_cache)] = stripes
    for u in range(num_users):
        for l in range(num_layers):
            got = natural[u * num_layers + l, : num_chunks * chunk_global]
            assert torch.equal(got, expected[(u, l)]), (
                f"sp_axis={sp_axis} user {u} layer {l}: {torch.count_nonzero(got != expected[(u, l)]).item()} "
                f"elements differ from the tokens written"
            )


def _rotated_chip_positions(kv_actual, sp, chunk_local):
    """Global token position carried by each chip-local input row after the op's KV-pad-aware
    rotation, mirroring the writer kernel's update_idxt math. positions[c][r] is the global
    position chip c's r-th input row will land at; rows whose position is >= the valid frontier
    are server pad. Slab-aware (handles kv_actual spanning multiple slabs)."""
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


@pytest.mark.parametrize(
    "mesh_device, sp_axis",
    [
        pytest.param(
            (2, 2), 0, marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"), id="2x2"
        ),
        pytest.param(
            (2, 4), 0, marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"), id="2x4"
        ),
        pytest.param(
            (8, 4), 0, marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"), id="8x4"
        ),
        # One 4x4 prefill stage (a Galaxy tray half): the cache's sequence is split over mesh axis 0.
        pytest.param(
            (4, 4), 0, marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"), id="4x4"
        ),
    ],
    indirect=["mesh_device"],
)
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES, ids=DTYPE_LAYOUT_IDS)
@pytest.mark.parametrize(
    "config_name, num_users, num_layers, new_isl_tiles_per_dev, cache_tokens_per_dev",
    [
        ("small", 2, 3, 4, 512),  # small
        ("repr", 2, 3, 20, 6400),  # representative
    ],
    ids=["small", "repr"],
)
@pytest.mark.parametrize("scenario", ["non_padded", "padded_partial"], ids=["non_padded", "padded_partial"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_multi_iteration_prefill(
    mesh_device,
    sp_axis,
    config_name,
    num_users,
    num_layers,
    new_isl_tiles_per_dev,
    cache_tokens_per_dev,
    scenario,
    dtype,
    layout,
    is_ci_env,
    is_ci_v2_env,
):
    """Multi-iteration prefill, multi-user / multi-layer.

    - non_padded: two full-chunk iterations (chunk-aligned, no rotation).
    - padded_partial: three iterations exercising whole-tile, non-zero pad offsets (the general
      case -- a whole-device pad boundary is just the offset == 0 special case). iter 0 fills the
      last device by one tile; iter 1 completes the last device (its write straddles a slab),
      fills the next device, and leaves device 1 partially filled by one tile; iter 2 is a full
      chunk that enters at device 1's tile offset (a second straddle).

    Each iteration sends server-rotated input; afterwards the cache is gathered, natural order is
    rebuilt, and every (user, layer) slot's valid prefix is checked for bit-exact equality against
    the inputs sent (read back through the same dtype encode/decode).
    """
    if dtype == ttnn.fp8_e4m3 and not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    if (is_ci_env or is_ci_v2_env) and not (config_name == "small" and scenario == "padded_partial"):
        pytest.skip("CI runs only the small padded_partial case; the others are subsets of it")
    tp_axis = 1 - sp_axis
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE
    C = new_isl_tiles_per_dev * tile  # per-device chunk (physical, fixed every iter)
    chunk_global = C * sp

    if scenario == "non_padded":
        new_actual_isls = [chunk_global, chunk_global]
    else:  # padded_partial: whole-tile boundary_offset != 0; boundary chip writes straddle slabs
        new_actual_isls = [(sp - 1) * C + tile, 2 * C, sp * C]
    # Each iteration writes exactly one chunk_global-token chunk, so the valid frontier can advance by
    # at most chunk_global per iteration. A larger advance would claim tokens valid that were never
    # written, leaving an unwritten hole -- e.g. a scenario tuned for sp>=2 (2*C) run at sp=1, where
    # chunk_global == C is smallest.
    assert all(
        isl <= chunk_global for isl in new_actual_isls
    ), f"each new_isl must be <= chunk_global ({chunk_global}); got {new_actual_isls}"
    cum_total = sum(new_actual_isls)
    cache_global = cache_tokens_per_dev * sp
    assert cum_total <= cache_global, f"valid tokens ({cum_total}) must fit the cache ({cache_global})"

    logger.info(
        f"sp={sp} chunk_local={C} chunk_global={chunk_global} cache_global={cache_global}; "
        f"new_isl per iter={new_actual_isls} (cum_total={cum_total})"
    )

    torch.manual_seed(0)
    sent = {
        (u, l): torch.randn(cum_total, KVPE_HEAD_DIM, dtype=torch.bfloat16)
        for u in range(num_users)
        for l in range(num_layers)
    }

    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_global,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_users * num_layers,
        dtype=dtype,
        layout=layout,
    )

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2

    # Composer to read tensors back: concat sp shards on the seq dim (chip-concat order), one tp copy.
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)

    mesh_device.enable_program_cache()
    # init_kvpe_cache zeros the cache on device (DRAMZeroFill), which registers its own one-time
    # program; snapshot the post-init count so the assert below measures only what the OP adds.
    entries_after_init = mesh_device.num_program_cache_entries()

    # Build the exact reference incrementally from the inputs we actually send (read back through the
    # same dtype encode/decode), placed at their natural global positions. The op is a pure copy, so
    # the gathered cache must byte-match this -- checked with exact equality, not PCC.
    expected = {
        (u, l): torch.zeros(cum_total, KVPE_HEAD_DIM, dtype=torch.bfloat16)
        for u in range(num_users)
        for l in range(num_layers)
    }

    kv_actual = 0
    for it, new_actual_isl in enumerate(new_actual_isls):
        positions = _rotated_chip_positions(kv_actual, sp, C)
        flat = [positions[c][r] for c in range(sp) for r in range(C)]  # chip-concat order
        valid_end = kv_actual + new_actual_isl
        logger.info(
            f"  iter {it}: kv_actual={kv_actual} new_isl={new_actual_isl} valid_end={valid_end} "
            f"pad_boundary_chip={(valid_end // C) % sp}"
        )
        gather_idx = torch.tensor([min(g, cum_total - 1) for g in flat], dtype=torch.long)
        pad_mask = torch.tensor([g >= valid_end for g in flat])
        valid_rows = (~pad_mask).nonzero(as_tuple=True)[0]
        flat_t = torch.tensor(flat, dtype=torch.long)
        for u in range(num_users):
            for l in range(num_layers):
                chunk = sent[(u, l)][gather_idx].clone()  # [chunk_global, KVPE_HEAD_DIM]
                chunk[pad_mask] = 0.0  # server pad rows
                tt_input = _make_input(
                    chunk.reshape(1, 1, chunk_global, KVPE_HEAD_DIM),
                    dtype,
                    layout,
                    mesh_device,
                    ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
                )
                # Read the input back in chip-concat order (row r carries global position flat[r]) and
                # scatter its valid rows into the natural-order reference.
                inp_rb = ttnn.to_torch(tt_input, mesh_composer=composer).to(torch.bfloat16)[0, 0]
                expected[(u, l)][flat_t[valid_rows]] = inp_rb[valid_rows]
                _update_kv(
                    kv_cache,
                    tt_input,
                    slot_idx=u,
                    kv_actual_global=kv_actual,
                    layer_idx=l,
                    num_layers=num_layers,
                    cluster_axis=sp_axis,
                    layout=layout,
                    mesh_device=mesh_device,
                )
        kv_actual = valid_end

    ttnn.synchronize_device(mesh_device)

    # kv_actual_global and slot_idx are device tensors (not in the program hash) and layer_idx is
    # hashed, so exactly one cached program per layer is reused across all iterations and users — the
    # op adds num_layers entries on top of init's fixed overhead (entries_after_init). Skip for fp8:
    # its tensors are built via ttnn.typecast, which adds its own cached programs and pollutes the
    # global count. Per-layer reuse is covered by the bf16/bfp8 cases.
    if dtype != ttnn.fp8_e4m3:
        assert mesh_device.num_program_cache_entries() == entries_after_init + num_layers, (
            f"op must reuse one cached program per layer across iterations/users; expected "
            f"{entries_after_init + num_layers} entries, got {mesh_device.num_program_cache_entries()}"
        )

    cache_host = ttnn.to_torch(kv_cache, mesh_composer=composer).to(torch.bfloat16)[
        :, :1, :, :
    ]  # [users*layers, 1, cache_global, KVPE_HEAD_DIM]

    # cache cell (chip c, local row lr) holds global position (lr//C)*chunk_global + c*C + (lr%C);
    # invert for every valid position to rebuild natural order from the chip-concatenated gather.
    p = torch.arange(cum_total)
    chip = (p % chunk_global) // C
    local_row = (p // chunk_global) * C + (p % C)
    dim2_idx = chip * cache_tokens_per_dev + local_row

    for u in range(num_users):
        for l in range(num_layers):
            batch_idx = u * num_layers + l
            recon = cache_host[batch_idx, 0, dim2_idx, :]  # [cum_total, KVPE_HEAD_DIM]
            assert torch.equal(recon, expected[(u, l)]), (
                f"user {u} layer {l}: cache valid prefix does not byte-match the inputs sent "
                f"(max abs diff {(recon.float() - expected[(u, l)].float()).abs().max().item()})"
            )
            logger.info(f"  user {u} layer {l}: exact match")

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
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES, ids=DTYPE_LAYOUT_IDS)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_metadata_matches_scalar(mesh_device, dtype, layout):
    """The per-element-tensor (traceable) path and the scalar path must produce bit-identical caches.

    Drives the traceable path from two 1-element uint32 DRAM tensors (slot_idx, kv_actual_global)
    that the writer reads on-device, and compares the written cache against the same write done via
    the original scalar signature. Exact equality (the op is a pure copy and both paths run the
    identical writer math) over a couple of (slot, start) chunks."""
    if dtype == ttnn.fp8_e4m3 and not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")

    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE

    num_users, num_layers = 2, 2
    new_isl_tiles_per_dev = 4
    cache_tokens_per_dev = 512
    chunk_local = new_isl_tiles_per_dev * tile  # per-device new tokens
    chunk_global = chunk_local * sp  # one global chunk
    cache_global = cache_tokens_per_dev * sp

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2  # split the chunk across sp devices
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)

    mesh_device.enable_program_cache()

    # (slot, layer, actual_start). Fix layer_idx=0 across cases so every metadata call hits — and must
    # REUSE — the same cached program; vary (slot, start): two chunk-aligned starts plus one NON-slab-
    # aligned start (chunk_global + one tile, so boundary chip 0 writes at a whole-tile offset while the
    # other chips stay on the slab base — the boundary-straddling write otherwise only exercised on the
    # scalar path). All fit the cache (4 chunks per slot). Program reuse is asserted after the loop.
    cases = [(0, 0, 0), (1, 0, chunk_global), (0, 0, chunk_global + tile)]
    entries_after_first = None

    torch.manual_seed(0)
    for slot_id, layer_idx, actual_start in cases:
        # 1) The two per-element metadata tensors the traceable path reads on-device.
        slot_t, kv_t = _make_meta_tensors(mesh_device, kv_actual_global=actual_start, slot_idx=slot_id)

        # 2) One shared KV input slab, and two identical freshly-zeroed caches.
        slab = torch.randn(chunk_global, KVPE_HEAD_DIM, dtype=torch.bfloat16).reshape(1, 1, chunk_global, KVPE_HEAD_DIM)
        tt_input = _make_input(
            slab,
            dtype,
            layout,
            mesh_device,
            ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
        )

        def _fresh_cache():
            return init_kvpe_cache(
                kvpe_cache_head_dim=KVPE_HEAD_DIM,
                mesh_device=mesh_device,
                seq_len=cache_global,
                mesh_shape=list(mesh_device.shape),
                sp_axis=sp_axis,
                num_kvpe_cache_layers=num_users * num_layers,
                dtype=dtype,
                layout=layout,
            )

        cache_meta = _fresh_cache()
        cache_scalar = _fresh_cache()

        # 3) Per-element-tensor path: slot_idx/kv_actual_global read on-device from slot_t/kv_t.
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache_meta,
            tt_input,
            slot_t,
            kv_t,
            layer_idx=layer_idx,
            num_layers=num_layers,
            cluster_axis=sp_axis,
        )
        # 4) Scalar path: original signature with host scalars.
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache_scalar,
            tt_input,
            slot_idx=slot_id,
            layer_idx=layer_idx,
            num_layers=num_layers,
            kv_actual_global=actual_start,
            cluster_axis=sp_axis,
        )
        ttnn.synchronize_device(mesh_device)

        # Compare only the VALID WRITTEN region (the chunk just written), not the whole cache: the
        # unwritten / aligned ROW_MAJOR page-padding cells are uninitialized and read back as
        # dtype-dependent garbage (e.g. NaN for bf16) that differs between the two separate cache
        # allocations — exactly what the existing single/multi-iteration tests sidestep. Both paths
        # run the identical writer with the same slot/offset, so the written region must byte-match.
        batch_idx = slot_id * num_layers + layer_idx
        # Per-chip write offset (tokens): chips before the boundary chip advance a full slab, the boundary
        # chip advances by its whole-tile pad offset, chips after it stay on the slab base. Chunk-aligned
        # starts make this uniform; the non-slab case makes it differ per chip (boundary chip straddles).
        # Mirrors the writer's update_idxt so we extract exactly the cells that were written.
        boundary_slab = actual_start // chunk_global
        boundary_chip = (actual_start // chunk_local) % sp
        boundary_offset = actual_start % chunk_local

        def _local_start_row(c):
            if c < boundary_chip:
                return (boundary_slab + 1) * chunk_local
            if c == boundary_chip:
                return boundary_slab * chunk_local + boundary_offset
            return boundary_slab * chunk_local

        def _written_slab(cache):
            host = ttnn.to_torch(cache, mesh_composer=composer).to(torch.float32)[:, :1, :, :]
            return torch.cat(
                [
                    host[
                        batch_idx,
                        0,
                        c * cache_tokens_per_dev
                        + _local_start_row(c) : c * cache_tokens_per_dev
                        + _local_start_row(c)
                        + chunk_local,
                        :,
                    ]
                    for c in range(sp)
                ],
                dim=0,
            )

        meta_slab = _written_slab(cache_meta)
        scalar_slab = _written_slab(cache_scalar)
        assert torch.equal(meta_slab, scalar_slab), (
            f"slot {slot_id} layer {layer_idx} start {actual_start}: per-element-tensor-path written slab differs "
            f"from scalar-path (max abs diff {(meta_slab - scalar_slab).abs().max().item()})"
        )
        logger.success(
            f"[{dtype}] slot {slot_id} layer {layer_idx} start {actual_start}: "
            f"per-element-tensor path == scalar path (bit-exact)"
        )
        # After the first case both programs (metadata + scalar, at layer 0) are compiled; capture the
        # count so we can assert no further growth across the remaining (varied slot/start, same layer)
        # cases — including the non-slab-aligned one.
        if entries_after_first is None:
            entries_after_first = mesh_device.num_program_cache_entries()
        ttnn.deallocate(slot_t)
        ttnn.deallocate(kv_t)
        ttnn.deallocate(tt_input)

    # The PR's core property: slot_idx / kv_actual_global are read on-device (never hashed), so successive
    # metadata-tensor calls at the same layer — including the non-slab-aligned one — reuse the one cached
    # metadata program (and the one scalar-path program) instead of recompiling per chunk.
    assert mesh_device.num_program_cache_entries() == entries_after_first, (
        f"program cache grew across metadata-tensor calls at a fixed layer — the metadata and scalar "
        f"programs should each compile once and be reused: {entries_after_first} -> "
        f"{mesh_device.num_program_cache_entries()}"
    )
    logger.info(f"program cache stable at {entries_after_first} entries across {len(cases)} metadata-path chunks")


def _natural_from_cache(cache_slot_rows, sp, chunk_local, cache_tokens_per_dev, chunk_global):
    """Un-rotate one cache slot read back in chip-concat order into natural token order.

    ``cache_slot_rows`` is [sp * cache_tokens_per_dev, head_dim] (the composer concatenates each chip's
    slab on the seq dim), and chip c's local row lr carries global position
    ``(lr // chunk_local) * chunk_global + c * chunk_local + (lr % chunk_local)`` -- the block-cyclic
    layout the writer targets."""
    nat = torch.empty_like(cache_slot_rows)
    for c in range(sp):
        for lr in range(cache_tokens_per_dev):
            pos = (lr // chunk_local) * chunk_global + c * chunk_local + (lr % chunk_local)
            nat[pos] = cache_slot_rows[c * cache_tokens_per_dev + lr]
    return nat


@pytest.mark.parametrize("mesh_device", [(2, 2), (2, 4)], ids=["2x2", "2x4"], indirect=True)
@pytest.mark.parametrize(
    "dtype, layout",
    [(ttnn.bfloat8_b, ttnn.TILE_LAYOUT), (ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)],
    ids=["bfp8_tile", "bf16_rm"],
)
@pytest.mark.parametrize("path", ["metadata", "scalar"], ids=["metadata", "scalar"])
@pytest.mark.parametrize(
    "case", ["mid_chunk", "tail_overflow", "tail_chip_jump"], ids=["mid_chunk", "tail_overflow", "tail_chip_jump"]
)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_valid_global_clamp(mesh_device, dtype, layout, path, case, expect_error):
    """`valid_global` keeps a chunk's PAD tail out of the cache.

    Three shapes: `mid_chunk` ends on a non-tile-aligned boundary (its 32-token block is written, the rest
    is not); `tail_overflow` pads one tile past the cache while its real tokens fit (the case the op
    rejects unclamped, asserted here too); `tail_chip_jump` has boundary_chip > 0, so the pre-boundary
    chips jump a whole slab past the cache end and must write NOTHING.

    Checked three ways and bit-exact against a sentinel-filled cache and poisoned pad rows: real rows
    match what was sent, rows past the real end still hold the sentinel, and the poison appears nowhere."""
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE

    chunk_local = 4 * tile
    chunk_global = chunk_local * sp
    slabs = 2
    cache_tokens_per_dev = slabs * chunk_local
    cache_global = cache_tokens_per_dev * sp
    num_layers = 2  # slot 0 is written, slot 1 is the neighbour that must stay untouched
    slot_id, layer_idx = 0, 0
    batch_idx = slot_id * num_layers + layer_idx

    if case == "mid_chunk":
        # Ends 5 tokens into a page row, so ceil-to-32 keeps the boundary row and drops the rest.
        kv_actual, valid_global = 0, chunk_global - 2 * tile - 5
    elif case == "tail_overflow":
        # Starts one tile off the slab grid in the last slab: padded window ends at cache_global + tile.
        kv_actual, valid_global = chunk_global + tile, cache_global
    else:
        # boundary_chip = (kv_actual / chunk_local) % sp > 0, in the LAST slab: every chip before the
        # boundary jumps a full slab, landing exactly at the end of its cache -- nothing to write.
        kv_actual, valid_global = cache_global - chunk_local + tile, cache_global
        assert (kv_actual // chunk_local) % sp > 0, "case must put the boundary chip past chip 0"
    write_end = -(-valid_global // tile) * tile
    assert write_end < kv_actual + chunk_global, "the case must leave a pad tail to clamp away"
    if case != "mid_chunk":
        assert kv_actual + chunk_global > cache_global >= write_end, "the case must overflow only in its pad"

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims)

    def _to_device(rows):
        return _make_input(rows.reshape(1, 1, chunk_global, KVPE_HEAD_DIM), dtype, layout, mesh_device, mapper)

    def _read_back(tt):
        """Rows as the device holds them, in chip-concat order, through the cache's own dtype."""
        return ttnn.to_torch(tt, mesh_composer=composer).to(torch.float32)[0, 0]

    mesh_device.enable_program_cache()
    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_global,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_layers,
        dtype=dtype,
        layout=layout,
    )

    # Sentinel: fill every slot, slab by slab, with UNCLAMPED chunk-aligned writes (natural order in,
    # so slab s lands at positions [s*chunk_global, (s+1)*chunk_global)).
    torch.manual_seed(7)
    sentinel = {b: torch.randn(cache_global, KVPE_HEAD_DIM, dtype=torch.bfloat16) for b in range(num_layers)}
    sentinel_dev = {}
    for b in range(num_layers):
        slab_rows = []
        for s in range(slabs):
            tt_slab = _to_device(sentinel[b][s * chunk_global : (s + 1) * chunk_global])
            slab_rows.append(_read_back(tt_slab))  # what the dtype actually stored
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                kv_cache,
                tt_slab,
                slot_idx=b // num_layers,
                layer_idx=b % num_layers,
                num_layers=num_layers,
                kv_actual_global=s * chunk_global,
                cluster_axis=sp_axis,
            )
            ttnn.deallocate(tt_slab)
        sentinel_dev[b] = torch.cat(slab_rows, dim=0)  # natural order, [cache_global, head_dim]
    ttnn.synchronize_device(mesh_device)

    # The chunk under test, in ROTATED order: chip c's row r carries positions[c][r]; rows past the real
    # end are pad and carry POISON.
    positions = _rotated_chip_positions(kv_actual, sp, chunk_local)
    poison = torch.full((KVPE_HEAD_DIM,), 8.0, dtype=torch.bfloat16)
    new_nat = torch.randn(chunk_global, KVPE_HEAD_DIM, dtype=torch.bfloat16)
    rotated = torch.stack(
        [
            new_nat[positions[c][r] - kv_actual] if positions[c][r] < write_end else poison
            for c in range(sp)
            for r in range(chunk_local)
        ]
    )
    tt_chunk = _to_device(rotated)
    sent_rows = _read_back(tt_chunk)  # rotated order, through the cache dtype
    sent_by_pos = {positions[c][r]: sent_rows[c * chunk_local + r] for c in range(sp) for r in range(chunk_local)}

    if case != "mid_chunk":  # unclamped, this write does not fit -- the op must still say so
        with expect_error(RuntimeError, "overflow global cache capacity"):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                kv_cache,
                tt_chunk,
                slot_idx=slot_id,
                layer_idx=layer_idx,
                num_layers=num_layers,
                kv_actual_global=kv_actual,
                cluster_axis=sp_axis,
            )

    if path == "metadata":
        slot_t, kv_t = _make_meta_tensors(mesh_device, kv_actual_global=kv_actual, slot_idx=slot_id)
        valid_t = _make_scalar_tensor(mesh_device, valid_global)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            kv_cache,
            tt_chunk,
            slot_t,
            kv_t,
            layer_idx=layer_idx,
            num_layers=num_layers,
            cluster_axis=sp_axis,
            valid_global=valid_t,
        )
        for t in (slot_t, kv_t, valid_t):
            ttnn.deallocate(t)
    else:
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            kv_cache,
            tt_chunk,
            slot_idx=slot_id,
            layer_idx=layer_idx,
            num_layers=num_layers,
            kv_actual_global=kv_actual,
            cluster_axis=sp_axis,
            valid_global=valid_global,
        )
    ttnn.synchronize_device(mesh_device)

    cache_host = ttnn.to_torch(kv_cache, mesh_composer=composer).to(torch.float32)[:, :1, :, :]
    for b in range(num_layers):
        nat = _natural_from_cache(cache_host[b, 0], sp, chunk_local, cache_tokens_per_dev, chunk_global)
        for pos in range(cache_global):
            if b == batch_idx and kv_actual <= pos < write_end:
                want, what = sent_by_pos[pos], f"the chunk's row for position {pos}"
            else:
                want, what = sentinel_dev[b][pos], "the sentinel (this row must not have been written)"
            assert torch.equal(
                nat[pos], want.to(torch.float32)
            ), f"[{case}/{path}] slot {b} position {pos} does not hold {what}" + (
                " -- POISON LEAKED (a pad row was written)" if torch.equal(nat[pos], poison.to(torch.float32)) else ""
            )
    logger.success(
        f"[{case}/{path}] clamp held: wrote [{kv_actual}, {write_end}) of a chunk spanning "
        f"[{kv_actual}, {kv_actual + chunk_global}) into a {cache_global}-token cache"
    )


def _alloc_multihead_cache(mesh_device, *, batch, heads, seq_local, head_dim, dtype, layout):
    """Cache with a per-chip HEAD dim > 1, ND-sharded exactly like the model caches (32-token bank
    chunks, round-robin over the DRAM grid). ``init_kvpe_cache`` is fixed at one head, so this is its
    multi-head sibling -- the layout ``allocate_dflash_kv_cache`` produces when
    ``num_key_value_heads > tp``."""
    from models.demos.common.prefill.runners.migration import get_num_dram_banks

    grid = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(bank_id, 0), ttnn.CoreCoord(bank_id, 0))
            for bank_id in range(get_num_dram_banks(mesh_device))
        ]
    )
    mem_config = ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.DRAM,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape=[1, 1, NUM_CONTIGUOUS_TOKENS_IN_DRAM_BANK, head_dim],
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )
    return ttnn.from_torch(
        torch.zeros(batch, heads, seq_local, head_dim, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=dtype,
        layout=layout,
        memory_config=mem_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param((1, 1), id="1x1"),
        pytest.param(
            (2, 2), marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"), id="2x2"
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("case", ["full", "clamped"], ids=["full", "clamped"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_multihead_head_stride(mesh_device, case):
    """A per-chip head dim > 1 must not smear rows across heads.

    The cache's head stride exceeds the input's once the cache is deeper than one chunk, so a core holding
    blocks either side of a head boundary must address each from its own (head, row) -- 64 heads x 7
    page-rows over ~110 cores puts several cores across one. `clamped` repeats it with valid_global, so the
    row clamp is checked per head rather than per core."""
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE

    heads, head_dim = 64, 64
    chunk_local = 7 * tile  # 7 page-rows/head: blocks (64*7=448) >> cores, boundaries every 7 blocks
    chunk_global = chunk_local * sp
    seq_local = 2 * chunk_local  # deeper than one chunk -> cache head stride != input head stride
    num_layers = 2
    layer_idx, slot_id = 0, 0
    valid_global = chunk_global - 2 * tile - 5 if case == "clamped" else None
    write_end = chunk_global if valid_global is None else -(-valid_global // tile) * tile

    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1

    mesh_device.enable_program_cache()
    cache = _alloc_multihead_cache(
        mesh_device,
        batch=num_layers,
        heads=heads,
        seq_local=seq_local,
        head_dim=head_dim,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
    )

    torch.manual_seed(3)
    src = torch.randn(1, heads, chunk_global, head_dim, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        src,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
    )
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache,
        tt_input,
        slot_idx=slot_id,
        layer_idx=layer_idx,
        num_layers=num_layers,
        kv_actual_global=0,
        cluster_axis=sp_axis,
        valid_global=valid_global,
    )
    ttnn.synchronize_device(mesh_device)

    # Chunk 0 at offset 0: chip c holds global positions [c*chunk_local, (c+1)*chunk_local) in its first
    # chunk_local rows, so concatenating the chips' slabs on the seq dim gives natural order directly.
    host = ttnn.to_torch(
        cache,
        mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape),
    ).to(torch.float32)[:num_layers, :, :, :head_dim]
    written = torch.cat([host[layer_idx, :, c * seq_local : c * seq_local + chunk_local, :] for c in range(sp)], dim=1)

    # Spill first: a misaddressed block shows up as a write past the chip's real rows, and that is
    # the more specific signal. It must read `host`, not `written` -- `written` holds exactly
    # chunk_local rows per chip, so unclamped (write_end == chunk_global) slicing it past write_end
    # yields nothing at all. Clamped, the per-head slice below is the dropped pad tail.
    for c in range(sp):
        tail = host[layer_idx, :, c * seq_local + chunk_local : (c + 1) * seq_local, :]
        assert torch.count_nonzero(tail) == 0, f"[{case}] chip {c}: wrote past its {chunk_local} real rows"
    assert torch.count_nonzero(host[1 - layer_idx]) == 0, "wrote into the neighbouring layer slot"
    for h in range(heads):
        assert torch.equal(written[h, :write_end], src[0, h, :write_end].to(torch.float32)), (
            f"[{case}] head {h}: rows [0, {write_end}) do not match what was sent -- a block landed in " f"another head"
        )
        assert torch.count_nonzero(written[h, write_end:]) == 0, f"[{case}] head {h}: wrote past {write_end}"
    logger.success(f"[{case}] {heads} heads x {chunk_local} rows placed exactly (write_end={write_end})")


# Input row window: several requests' K/V stacked along each chip's rows (a batched prefill step), each written
# to its own slot from its rows of the stacked input. (slot, kv_actual_global in chunks of that lane, rows per
# chip in tiles). The last lane starts one tile short of a chunk boundary: partway through a chip's two-tile stripe,
# so its write crosses into the next chunk (and, on 2x2, the next chip).
_WINDOW_LANES = [(0, 3, 1), (1, 0, 1), (2, 1, 2), (3, 2, 2)]


@pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param((1, 1), id="1x1"),
        pytest.param(
            (2, 2), marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 2), topology="mesh-2x2"), id="2x2"
        ),
        # 2x4 is the shape L2's dp_op_unit_tests selects for this op; 8x4 is a BH Galaxy.
        pytest.param(
            (2, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"), id="2x4"
        ),
        pytest.param(
            (8, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"), id="8x4"
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES[:2], ids=DTYPE_LAYOUT_IDS[:2])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_input_row_window(mesh_device, dtype, layout):
    """A windowed write of a stacked multi-head input matches slice-then-write bit for bit, for four lanes at
    different slots and depths; same-size lanes hit the program cache at a new offset."""
    sp_axis = 0
    sp = mesh_device.shape[sp_axis]
    tile = ttnn.TILE_SIZE
    heads, head_dim, num_layers, layer_idx = 4, 128, 2, 1
    lane_rows = [n * tile for _, _, n in _WINDOW_LANES]
    stacked_local = sum(lane_rows)
    seq_local = 8 * tile

    mesh_device.enable_program_cache()
    caches = [
        _alloc_multihead_cache(
            mesh_device,
            batch=len(_WINDOW_LANES) * num_layers,
            heads=heads,
            seq_local=seq_local,
            head_dim=head_dim,
            dtype=dtype,
            layout=layout,
        )
        for _ in range(2)
    ]
    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)
    torch.manual_seed(5)
    stacked = _make_input(
        torch.randn(1, heads, sp * stacked_local, head_dim, dtype=torch.bfloat16), dtype, layout, mesh_device, mapper
    )

    def write(cache, tensor, slot, kv_actual, **window):
        # Tensor-metadata form, the one traced prefill uses.
        slot_t, kv_t = _make_meta_tensors(mesh_device, kv_actual_global=kv_actual, slot_idx=slot)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache,
            tensor,
            slot_idx=slot_t,
            kv_actual_global=kv_t,
            layer_idx=layer_idx,
            num_layers=num_layers,
            cluster_axis=sp_axis,
            **window,
        )
        ttnn.deallocate(slot_t)
        ttnn.deallocate(kv_t)

    lanes = []
    offset = 0
    for (slot, depth, _), rows in zip(_WINDOW_LANES, lane_rows):
        lanes.append((slot, depth * rows * sp - (tile if slot == 3 else 0), offset, rows))
        offset += rows
    for slot, kv_actual, offset, rows in lanes:
        sliced = ttnn.slice(stacked, (0, 0, offset, 0), (1, heads, offset + rows, head_dim))
        write(caches[0], sliced, slot, kv_actual)
        ttnn.deallocate(sliced)
    # The windowed writes alone: one program per distinct row count, whatever the offsets.
    entries_before = mesh_device.num_program_cache_entries()
    for slot, kv_actual, offset, rows in lanes:
        write(caches[1], stacked, slot, kv_actual, input_row_offset=offset, input_rows=rows)
    ttnn.synchronize_device(mesh_device)
    distinct_rows = len(set(lane_rows))
    assert mesh_device.num_program_cache_entries() == entries_before + distinct_rows, (
        f"{len(lanes)} windowed writes of {distinct_rows} row counts should add {distinct_rows} programs, added "
        f"{mesh_device.num_program_cache_entries() - entries_before}"
    )

    reference, windowed = (
        [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(cache.cpu())] for cache in caches
    )
    for chip, (a, b) in enumerate(zip(reference, windowed)):
        assert torch.count_nonzero(a) > 0, f"chip {chip}: the reference wrote nothing"
        assert torch.equal(a, b), f"chip {chip}: windowed write differs from slice + write"
    logger.success(f"{len(_WINDOW_LANES)} windows of a {stacked_local}-row stacked input match slice + write")


@pytest.mark.parametrize(
    "mesh_device",
    [
        pytest.param((1, 1), id="1x1"),
        pytest.param(
            (2, 4), marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"), id="2x4"
        ),
    ],
    indirect=True,
)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_input_row_window_rejects(mesh_device, expect_error):
    """A window must be tile-aligned, non-empty and inside the input, on cache misses and hits alike."""
    tile = ttnn.TILE_SIZE
    cache = _alloc_multihead_cache(
        mesh_device, batch=1, heads=1, seq_local=8 * tile, head_dim=128, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    tensor = ttnn.from_torch(
        torch.zeros(1, 1, 4 * tile, 128, dtype=torch.bfloat16),
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    slot_t, kv_t = _make_meta_tensors(mesh_device, kv_actual_global=0, slot_idx=0)
    kwargs = dict(slot_idx=slot_t, kv_actual_global=kv_t, layer_idx=0, num_layers=1, cluster_axis=0)
    window_cases = [
        (16, tile),  # misaligned
        (0, 0),  # empty
        (3 * tile, 2 * tile),  # past the end
        (4 * tile, None),  # offset alone, past the end
        (2**32 - tile, 2 * tile),  # offset + rows wraps in uint32
    ]
    for offset, rows in window_cases:
        window = dict(input_row_offset=offset) | ({} if rows is None else dict(input_rows=rows))
        with expect_error(RuntimeError, "input row window"):
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, tensor, **window, **kwargs)

    # The offset is not hashed, so a cache hit must re-check it: prime a 2-tile window, then reuse its program
    # with an offset that runs past the end.
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        cache, tensor, input_row_offset=0, input_rows=2 * tile, **kwargs
    )
    with expect_error(RuntimeError, "input row window"):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, tensor, input_row_offset=3 * tile, input_rows=2 * tile, **kwargs
        )


# KV dedup: the op gets a TP-REPLICATED input and each chip persists only its own 1/tp window, so the two
# mesh axes linearize into one block-cyclic axis of sp*tp with per-chip chunk Cl = chunk_local/tp.
# The per-device rank must produce the same result with and without fabric.
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param((1, 4), {}, id="1x4"),
        pytest.param((2, 2), {}, id="2x2"),
        pytest.param((2, 4), {}, id="2x4"),
        pytest.param(
            (2, 4),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="fabric2d-2x4",
        ),
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES, ids=DTYPE_LAYOUT_IDS)
@pytest.mark.parametrize(
    "config_name, num_users, num_layers, cl_tiles_per_dev, cache_tokens_per_dev",
    [
        ("small", 2, 3, 2, 512),  # 2 users x 3 layers, 2-tile per-chip written chunk (Cl=64), 512 cache/dev
    ],
    ids=["small"],
)
@pytest.mark.parametrize("scenario", ["non_padded", "padded_partial"], ids=["non_padded", "padded_partial"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_tp_sharded(
    mesh_device,
    config_name,
    num_users,
    num_layers,
    cl_tiles_per_dev,
    cache_tokens_per_dev,
    scenario,
    dtype,
    layout,
    is_ci_env,
    is_ci_v2_env,
):
    """SP x TP -sharded (deduplicated) KV cache, multi-iteration, multi-user / multi-layer.

    The cache is sharded across BOTH mesh axes: each of the F = sp*tp chips stores a distinct 1/(sp*tp)
    slice, versus the SP-only path where every TP chip replicates its SP row. The op is fed the same
    TP-REPLICATED [1,1,chunk_local,D] input on every TP chip and slices its own 1/tp window internally.

    The CACHE is single-axis block-cyclic over F = sp*tp chips with per-chip chunk Cl = chunk_local/tp, so
    the readback inverts on (F, Cl). The INPUT is rotated coarsely at (sp, chunk_local) -- those two
    granularities are the whole subtlety here, and they coincide only when kv_actual is stripe-aligned.

    non_padded: two chunk-aligned iterations (no rotation). padded_partial: three iterations with a
    whole-tile boundary offset, so the boundary chip's write straddles a slab. Bit-EXACT, not PCC (the op
    is a pure copy, so the reference is the input read back through the same dtype encode/decode)."""
    if dtype == ttnn.fp8_e4m3 and not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    if (is_ci_env or is_ci_v2_env) and scenario != "padded_partial":
        pytest.skip("CI runs only the padded_partial case; non_padded is a subset of it")
    sp_axis, tp_axis = 0, 1
    sp = mesh_device.shape[sp_axis]
    tp = mesh_device.shape[tp_axis]
    assert tp > 1, "this test exercises the TP-sharded path; tp must be > 1"
    F = sp * tp  # linearized block-cyclic chip count
    tile = ttnn.TILE_SIZE

    Cl = cl_tiles_per_dev * tile  # tokens each chip actually WRITES per chunk (= chunk_local / tp)
    chunk_local = Cl * tp  # per-SP-chip input rows (TP-replicated across the tp chips of that row)
    chunk_global = Cl * F  # one global chunk = one block-cyclic slab across all F chips
    cache_global = cache_tokens_per_dev * F

    if scenario == "non_padded":
        new_actual_isls = [chunk_global, chunk_global]
    else:  # padded_partial: whole-tile boundary_offset != 0; boundary chip write straddles a slab
        new_actual_isls = [(F - 1) * Cl + tile, 2 * Cl, F * Cl]
    assert all(
        isl <= chunk_global for isl in new_actual_isls
    ), f"each new_isl must be <= chunk_global ({chunk_global}); got {new_actual_isls}"
    cum_total = sum(new_actual_isls)
    assert cum_total <= cache_global, f"valid tokens ({cum_total}) must fit the cache ({cache_global})"

    logger.info(
        f"sp={sp} tp={tp} F={F} Cl={Cl} chunk_local={chunk_local} chunk_global={chunk_global} "
        f"cache_global={cache_global}; new_isl per iter={new_actual_isls} (cum_total={cum_total})"
    )

    torch.manual_seed(0)
    sent = {
        (u, l): torch.randn(cum_total, KVPE_HEAD_DIM, dtype=torch.bfloat16)
        for u in range(num_users)
        for l in range(num_layers)
    }

    # init_kvpe_cache divides seq_len by sp only, so seq_len = cache_tokens_per_dev * sp lands exactly
    # cache_tokens_per_dev rows per PHYSICAL device -- the 1/(sp*tp) slab we want, no tp_axis needed.
    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_tokens_per_dev * sp,
        mesh_shape=list(mesh_device.shape),
        sp_axis=sp_axis,
        num_kvpe_cache_layers=num_users * num_layers,
        dtype=dtype,
        layout=layout,
    )

    # Input is sharded across SP (chunk_local rows per SP chip) and REPLICATED across TP.
    input_shard_dims = [None, None]
    input_shard_dims[sp_axis] = 2

    # Concat SP on the seq dim but KEEP every TP shard on dim 1 -- they are distinct now, not copies. So
    # gathered[b, tp_coord, sp_coord*cache_tokens_per_dev + local_row, :] is device (sp_coord, tp_coord)'s.
    concat_dims = [None, None]
    concat_dims[sp_axis] = 2
    concat_dims[tp_axis] = 1
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(concat_dims), mesh_shape=mesh_device.shape)

    mesh_device.enable_program_cache()
    entries_after_init = mesh_device.num_program_cache_entries()

    expected = {
        (u, l): torch.zeros(cum_total, KVPE_HEAD_DIM, dtype=torch.bfloat16)
        for u in range(num_users)
        for l in range(num_layers)
    }

    kv_actual = 0
    for it, new_actual_isl in enumerate(new_actual_isls):
        # Input rotation is COARSE (sp, chunk_local) -- the caller's contract, since hidden states are
        # seq-sharded across SP only. Deliberately NOT the fine (F, Cl) rotation: no real caller produces
        # that, and assuming it mis-assigns rows whenever kv_actual is not stripe-aligned (was PCC 0.62).
        positions = _rotated_chip_positions(kv_actual, sp, chunk_local)
        flat = [positions[j][r] for j in range(sp) for r in range(chunk_local)]  # SP-shard order
        valid_end = kv_actual + new_actual_isl
        logger.info(
            f"  iter {it}: kv_actual={kv_actual} new_isl={new_actual_isl} valid_end={valid_end} "
            f"boundary_chip={(valid_end // Cl) % F}"
        )
        gather_idx = torch.tensor([min(g, cum_total - 1) for g in flat], dtype=torch.long)
        pad_mask = torch.tensor([g >= valid_end for g in flat])
        valid_rows = (~pad_mask).nonzero(as_tuple=True)[0]
        flat_t = torch.tensor(flat, dtype=torch.long)
        for u in range(num_users):
            for l in range(num_layers):
                chunk = sent[(u, l)][gather_idx].clone()  # [chunk_global, KVPE_HEAD_DIM]
                chunk[pad_mask] = 0.0  # server pad rows
                tt_input = _make_input(
                    chunk.reshape(1, 1, chunk_global, KVPE_HEAD_DIM),
                    dtype,
                    layout,
                    mesh_device,
                    ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=input_shard_dims),
                )
                # Read the input back in chip-concat order (one TP copy; replicated) and scatter its
                # valid rows into the natural-order reference.
                inp_rb = ttnn.to_torch(tt_input, mesh_composer=composer).to(torch.bfloat16)[0, 0]
                expected[(u, l)][flat_t[valid_rows]] = inp_rb[valid_rows]
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    kv_cache,
                    tt_input,
                    slot_idx=u,
                    layer_idx=l,
                    num_layers=num_layers,
                    kv_actual_global=kv_actual,
                    cluster_axis=sp_axis,
                    tp_axis=tp_axis,
                )
        kv_actual = valid_end

    ttnn.synchronize_device(mesh_device)

    # One cached program per layer, reused across iterations/users (layer_idx is hashed, tp_axis is
    # structural but constant). Skip fp8: its typecast inputs add programs and pollute the count.
    if dtype != ttnn.fp8_e4m3:
        assert mesh_device.num_program_cache_entries() == entries_after_init + num_layers, (
            f"op must reuse one cached program per layer; expected {entries_after_init + num_layers} "
            f"entries, got {mesh_device.num_program_cache_entries()}"
        )

    # gathered: [users*layers, tp, sp*cache_tokens_per_dev, KVPE_HEAD_DIM]
    gathered = ttnn.to_torch(kv_cache, mesh_composer=composer).to(torch.bfloat16)

    # Invert the linearized layout: natural position p lives on logical chip L = (p % chunk_global)//Cl,
    # i.e. physical (L//tp, L%tp), at local cache row (p//chunk_global)*Cl + (p%Cl).
    p = torch.arange(cum_total)
    L = (p % chunk_global) // Cl
    sp_coord = L // tp
    tp_coord = L % tp
    local_row = (p // chunk_global) * Cl + (p % Cl)
    dim2_idx = sp_coord * cache_tokens_per_dev + local_row

    for u in range(num_users):
        for l in range(num_layers):
            batch_idx = u * num_layers + l
            recon = gathered[batch_idx, tp_coord, dim2_idx, :]  # [cum_total, KVPE_HEAD_DIM]
            assert torch.equal(recon, expected[(u, l)]), (
                f"user {u} layer {l}: TP-sharded cache valid prefix does not byte-match the inputs sent "
                f"(max abs diff {(recon.float() - expected[(u, l)].float()).abs().max().item()})"
            )
            logger.info(f"  user {u} layer {l}: exact match")

    logger.info(f"program cache entries: {mesh_device.num_program_cache_entries()}")


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (2, 4),
            fabric2d_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
            id="fabric2d-2x4",
        ),
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        ),
    ],
    indirect=True,
)
@pytest.mark.parametrize("dtype, layout", DTYPE_LAYOUT_CASES, ids=DTYPE_LAYOUT_IDS)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_on_offset_submesh(mesh_device, dtype, layout):
    """Bottom half of the box: fabric chip ids are not the submesh's row-major order. Bit-exact."""
    rows, cols = mesh_device.shape
    submesh = mesh_device.create_submesh(ttnn.MeshShape(rows // 2, cols), offset=ttnn.MeshCoordinate(rows // 2, 0))
    test_update_padded_kv_cache_tp_sharded(
        submesh, "small", 2, 3, 2, 512, "padded_partial", dtype, layout, False, False
    )


@pytest.mark.parametrize("mesh_device", _full_mesh_update_cases(), indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 1048576}], indirect=True)
@pytest.mark.parametrize("use_metadata", [False, True], ids=["scalar", "metadata"])
@pytest.mark.parametrize("tp_dedup", [False, True], ids=["sp", "sp_tp"])
@pytest.mark.timeout(0)
@pytest.mark.parametrize("cache_format", ["bf16", "scaled_fp8"])
@pytest.mark.parametrize("use_valid", [False, True], ids=["full", "clamped"])
def test_update_padded_kv_cache_split_inputs(mesh_device, use_metadata, tp_dedup, cache_format, use_valid):
    _check_split_cache_inputs(mesh_device, use_metadata, tp_dedup, cache_format, use_valid)


def _check_split_cache_inputs(mesh_device, use_metadata, tp_dedup, cache_format, use_valid, chunk_local=None):
    """Fused tiled-input writes match the packed path across slots, rotated starts and partial chunks. A scaled-FP8
    cache is written by the quantizing path, against per_token_cast_to_fp8 + pack_scaled_fp8_kv_cache.

    Two calls use different buffers and scalar/metadata bindings with the same cached program.
    The metadata variant additionally replays a trace after replacing its start/slot/end values.
    """
    scaled_fp8 = cache_format == "scaled_fp8"
    if scaled_fp8 and not is_blackhole():
        pytest.skip("scaled FP8 cache requires Blackhole")
    sp, tp = mesh_device.shape
    chunk_local = chunk_local or (256 if scaled_fp8 else 64) * tp
    stripe = chunk_local // tp if tp_dedup else chunk_local
    cache_local = stripe * 4
    num_layers, num_users = 2, 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, None))
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, 1))

    def make_cache():
        return init_kvpe_cache(
            kvpe_cache_head_dim=656 if scaled_fp8 else 576,
            mesh_device=mesh_device,
            seq_len=cache_local * sp,
            mesh_shape=list(mesh_device.shape),
            sp_axis=0,
            num_kvpe_cache_layers=num_users * num_layers,
            dtype=ttnn.fp8_e4m3 if scaled_fp8 else ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )

    fused, reference = make_cache(), make_cache()
    torch.manual_seed(17)
    trace_id = None
    try:
        for call, (slot, start, valid) in enumerate(
            [(0, 0, sp * chunk_local - 17), (1, 32, 32 + sp * chunk_local - 47)]
        ):
            source = torch.randn(1, 1, sp * chunk_local, 576, dtype=torch.bfloat16)
            latent = _make_input(source[..., :512].contiguous(), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mapper)
            rope = _make_input(source[..., 512:].contiguous(), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, mapper)
            if scaled_fp8:
                packed = _packed_scaled_fp8(latent, rope)
            else:
                packed = _make_input(source, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh_device, mapper)
            kwargs = dict(layer_idx=1, num_layers=num_layers, cluster_axis=0, tp_axis=1 if tp_dedup else None)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                reference,
                packed,
                slot_idx=slot,
                kv_actual_global=start,
                valid_global=valid if use_valid else None,
                **kwargs,
            )
            if use_metadata:
                slot_t = _make_scalar_tensor(mesh_device, slot)
                start_t = _make_scalar_tensor(mesh_device, start)
                valid_t = _make_scalar_tensor(mesh_device, valid)
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    fused,
                    latent,
                    slot_t,
                    start_t,
                    valid_global=valid_t if use_valid else None,
                    rope=rope,
                    **kwargs,
                )
            else:
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    fused,
                    latent,
                    slot_idx=slot,
                    kv_actual_global=start,
                    valid_global=valid if use_valid else None,
                    rope=rope,
                    **kwargs,
                )
            assert torch.equal(
                ttnn.to_torch(fused, mesh_composer=composer).view(torch.uint8),
                ttnn.to_torch(reference, mesh_composer=composer).view(torch.uint8),
            )
        if use_metadata:
            trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                fused,
                latent,
                slot_t,
                start_t,
                valid_global=valid_t if use_valid else None,
                rope=rope,
                **kwargs,
            )
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
            new_slot, new_start = 0, sp * chunk_local
            new_valid = new_start + sp * chunk_local - 19
            for tensor, value in [(slot_t, new_slot), (start_t, new_start), (valid_t, new_valid)]:
                payload = torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1)
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(payload, dtype=ttnn.uint32), tensor)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                reference,
                packed,
                slot_idx=new_slot,
                kv_actual_global=new_start,
                valid_global=new_valid if use_valid else None,
                **kwargs,
            )
            assert torch.equal(
                ttnn.to_torch(fused, mesh_composer=composer).view(torch.uint8),
                ttnn.to_torch(reference, mesh_composer=composer).view(torch.uint8),
            )
    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)


@pytest.mark.parametrize("mesh_device", [pytest.param((2, 2), id="2x2")], indirect=True)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 1048576}], indirect=True)
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_tiled_fp8_wraparound(mesh_device):
    """Assign three 32-token tile rows (twelve quantize units) per core so the staging CBs wrap."""
    if not is_blackhole():
        pytest.skip("scaled FP8 cache requires Blackhole")
    grid = mesh_device.compute_with_storage_grid_size()
    chunk_local = 32 * 3 * grid.x * grid.y * mesh_device.shape[1]
    _check_split_cache_inputs(mesh_device, True, True, "scaled_fp8", True, chunk_local)


@pytest.mark.parametrize("mesh_device", [pytest.param((2, 2), id="2x2")], indirect=True)
@pytest.mark.parametrize("scaled_fp8", [False, True], ids=["bf16", "scaled_fp8"])
def test_update_padded_kv_cache_split_rejects_transposed_tiles(mesh_device, scaled_fp8, expect_error):
    if scaled_fp8 and not is_blackhole():
        pytest.skip("scaled FP8 cache requires Blackhole")
    sp = mesh_device.shape[0]
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, None))

    def upload(width, transposed=False):
        tensor = ttnn.from_torch(
            torch.randn(1, 1, sp * 32, width, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=mapper,
            tile=ttnn.Tile((32, 32), transpose_tile=transposed),
        )
        assert tensor.get_tile().transpose_within_face == transposed
        assert tensor.get_tile().transpose_of_faces == transposed
        return ttnn.to_device(tensor, mesh_device)

    latent, rope = upload(512), upload(64)
    cache = init_kvpe_cache(
        kvpe_cache_head_dim=656 if scaled_fp8 else 576,
        mesh_device=mesh_device,
        seq_len=sp * 32,
        mesh_shape=list(mesh_device.shape),
        sp_axis=0,
        num_kvpe_cache_layers=1,
        dtype=ttnn.fp8_e4m3 if scaled_fp8 else ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    kwargs = dict(slot_idx=0, layer_idx=0, num_layers=1, kv_actual_global=0, cluster_axis=0)
    # Warm the normal tile program first: a transpose must be rejected on cache hits too.
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, latent, rope=rope, **kwargs)
    with expect_error(RuntimeError, "ordinary face order"):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, latent, rope=upload(64, True), **kwargs)
    with expect_error(RuntimeError, "ordinary face order"):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(cache, upload(512, True), rope=rope, **kwargs)


def _packed_scaled_fp8(latent, rope):
    """Scaled-FP8 cache rows for TILE BF16 latent and RoPE, the unfused way: per_token_cast_to_fp8 with power-of-two
    scales, then pack_scaled_fp8_kv_cache (DRAM, ROW_MAJOR), for a plain page copy into the cache."""
    dram = ttnn.DRAM_MEMORY_CONFIG
    latent_fp8, scales = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8(
        ttnn.to_layout(latent, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram),
        memory_config=dram,
        round_scale_to_power_of_two=True,
    )
    rope_rm = ttnn.to_layout(rope, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    packed = ttnn.experimental.deepseek_prefill.pack_scaled_fp8_kv_cache(latent_fp8, scales, rope_rm)
    for t in (latent_fp8, scales, rope_rm):
        ttnn.deallocate(t)
    return packed


ENCODING_MESHES = [
    pytest.param(
        (1, 1),
        0,
        None,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 1), topology="mesh-1x1"),
        id="1x1",
    ),
    pytest.param(
        (2, 4),
        0,
        1,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(2, 4), topology="mesh-2x4"),
        id="2x4-tp1",
    ),
]
# The Galaxy leg of CI takes the 4x4 row.
KEY_LIMIT_MESHES = [
    *ENCODING_MESHES,
    pytest.param(
        (4, 4),
        0,
        1,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        id="4x4-tp1",
    ),
]


def _cache_rows(cache, mesh_device, sp_axis, tp_axis):
    """The cache's rows in stripe order (a TP-deduped cache) or concatenated over SP (TP-replicated)."""
    if tp_axis is not None:
        return striped_cache_to_host(cache, mesh_device, sp_axis)
    return ttnn.to_torch(cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=2))


@pytest.mark.parametrize("mesh_device, sp_axis, tp_axis", ENCODING_MESHES, indirect=["mesh_device"])
# c10240 puts several units on a core, some starting a tile row (RoPE) mid-core; its inputs live in DRAM.
@pytest.mark.parametrize("chunk_local", [128, 640, 10240], ids=["c128", "c640", "c10240"])
@pytest.mark.parametrize("path", ["scalar", "metadata"])
@pytest.mark.parametrize("clamp", [False, True], ids=["full", "clamped"])
# dispatch: MLA's dispatch sub-device (the top rows), where cores that split a row each write 4-byte fields into its
# shared scale field.
@pytest.mark.parametrize("cores", ["all", "dispatch"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_quantizing_write_matches_cast(
    mesh_device, sp_axis, tp_axis, chunk_local, path, clamp, cores
):
    """A BF16 latent written into a scaled-FP8 cache is quantized by the op itself. Its cache rows must equal,
    byte for byte, per_token_cast_to_fp8(round_scale_to_power_of_two=True) + pack_scaled_fp8_kv_cache written
    by a plain page copy, over consecutive chunks at aligned and unaligned starts, on the scalar and metadata
    paths, with and without a valid_global clamp, on every worker core or on MLA's dispatch cores."""
    if not is_blackhole():
        pytest.skip("FP8_E4M3 is Blackhole-only")
    sub_core_grids = (
        dispatch_grids(mesh_device.compute_with_storage_grid_size(), chunk_local)[1] if cores == "dispatch" else None
    )
    input_memory_config = ttnn.DRAM_MEMORY_CONFIG if chunk_local > 640 else ttnn.L1_MEMORY_CONFIG
    sp = mesh_device.shape[sp_axis]
    tp = 1 if tp_axis is None else mesh_device.shape[tp_axis]
    num_users, num_layers = 2, 2
    chunk_global = sp * chunk_local
    starts = [0, chunk_global, chunk_global + 3 * ttnn.TILE_SIZE]
    cache_tokens_per_chip = 4 * chunk_global // (sp * tp)

    def make_cache():
        return init_mla_kv_cache(
            cache_format=MlaKvCacheFormat.SCALED_FP8,
            hf_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64),
            mesh_device=mesh_device,
            seq_len=cache_tokens_per_chip * sp * tp,
            mesh_shape=list(mesh_device.shape),
            sp_axis=sp_axis,
            num_kvpe_cache_layers=num_users * num_layers,
            tp_axis=tp_axis,
        ).storage

    reference_cache, fused_cache = make_cache(), make_cache()
    shard_dims = [None, None]
    shard_dims[sp_axis] = 2  # the chunk split over SP, replicated over TP, as MLA's KV stem output is
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)

    def to_device(t):
        return ttnn.from_torch(
            t,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=input_memory_config,
            mesh_mapper=mapper,
        )

    def scalar_tensor(value):
        return ttnn.from_torch(
            torch.tensor([value], dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    torch.manual_seed(23)
    for user in range(num_users):
        for layer in range(num_layers):
            for start in starts:
                # Per-token magnitudes spanning several binades exercise the power-of-two scales.
                magnitude = torch.exp2(torch.randint(-12, 8, (1, 1, chunk_global, 1)).float())
                latent = (torch.randn(1, 1, chunk_global, 512) * magnitude).to(torch.bfloat16)
                latent[..., :7, :128] = 0  # all-zero blocks take the clamped scale
                rope = torch.randn(1, 1, chunk_global, 64, dtype=torch.bfloat16)
                tt_latent, tt_rope = to_device(latent), to_device(rope)
                valid = start + chunk_global * 3 // 4 - 3 if clamp else None
                if path == "metadata":
                    meta = [scalar_tensor(user), scalar_tensor(start)]
                    position = dict(valid_global=scalar_tensor(valid) if clamp else None)
                else:
                    meta = []
                    position = dict(slot_idx=user, kv_actual_global=start, valid_global=valid)
                common = dict(layer_idx=layer, num_layers=num_layers, cluster_axis=sp_axis, tp_axis=tp_axis)

                packed = _packed_scaled_fp8(tt_latent, tt_rope)
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    reference_cache, packed, *meta, **position, **common
                )
                ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                    fused_cache, tt_latent, *meta, **position, **common, rope=tt_rope, sub_core_grids=sub_core_grids
                )
                for t in (packed, tt_latent, tt_rope):
                    ttnn.deallocate(t)
    ttnn.synchronize_device(mesh_device)

    expected = _cache_rows(reference_cache, mesh_device, sp_axis, tp_axis).contiguous().view(torch.uint8)
    got = _cache_rows(fused_cache, mesh_device, sp_axis, tp_axis).contiguous().view(torch.uint8)
    assert torch.count_nonzero(expected) > 0
    mismatched_rows = (got != expected).any(dim=-1).nonzero()
    assert mismatched_rows.numel() == 0, (
        f"{mismatched_rows.shape[0]} cache rows differ from the cast + pack write; first at "
        f"(slot, row) {mismatched_rows[0].tolist()}, byte columns "
        f"{(got != expected)[tuple(mismatched_rows[0].tolist())].nonzero().flatten()[:16].tolist()}"
    )


def _limit_probe_keys(tokens, generator):
    """BF16 index keys [1, 1, tokens, 128] with a last value of 1. The largest value of a group lies in any binade
    from 2^-6 to 2^2; every value is a multiple of a quarter BFP4 step, ties included; an eighth of the groups goes
    100 times past the limit, and some are zero."""
    groups = (1, 1, tokens, INDEX_KEY_DIM // BFP4_GROUP, 1)
    quarter_step = torch.exp2(torch.randint(-10, -1, groups, generator=generator).float())
    keys = torch.randint(-31, 32, (*groups[:-1], BFP4_GROUP), generator=generator) * quarter_step
    keys = torch.where(torch.rand(groups, generator=generator) < 1 / 8, keys * 100, keys)
    keys = torch.where(torch.rand(groups, generator=generator) < 1 / 16, 0, keys).flatten(-2)
    keys[..., -1] = 1
    return keys.to(torch.bfloat16)


@pytest.mark.parametrize("mesh_device, sp_axis, tp_axis", KEY_LIMIT_MESHES, indirect=["mesh_device"])
# c10240: more tiles than the output CB.
@pytest.mark.parametrize("chunk_local", [128, 10240], ids=["c128", "c10240"])
@pytest.mark.parametrize("path", ["scalar", "metadata"])
@pytest.mark.timeout(0)
def test_update_padded_kv_cache_key_limit_matches_host_encoding(mesh_device, sp_axis, tp_axis, chunk_local, path):
    """BF16 keys written with key_limit equal, value for value, a plain copy of the clamped keys the host encoded to
    BFP4 (nearest, ties to even), over chunks at aligned and unaligned starts whose last ends early (valid_global).
    The 1 in every key's last value is stored exactly."""
    sp = mesh_device.shape[sp_axis]
    tp = 1 if tp_axis is None else mesh_device.shape[tp_axis]
    chunk_global = sp * chunk_local
    last_start = chunk_global + 3 * ttnn.TILE_SIZE
    chunks = [(0, chunk_global), (last_start, last_start + chunk_global * 3 // 4 - 3)]
    layer, num_layers = 1, 2

    def make_cache():
        return init_kvpe_cache(
            kvpe_cache_head_dim=INDEX_KEY_DIM,
            mesh_device=mesh_device,
            seq_len=3 * chunk_global,
            mesh_shape=list(mesh_device.shape),
            sp_axis=sp_axis,
            num_kvpe_cache_layers=num_layers,
            dtype=ttnn.bfloat4_b,
            tp_axis=tp_axis,
        )

    shard_dims = [None, None]
    shard_dims[sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=shard_dims)

    def to_device(keys, dtype):
        return ttnn.from_torch(
            keys,
            device=mesh_device,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    reference_cache, limited_cache = make_cache(), make_cache()
    generator = torch.Generator().manual_seed(29)
    for start, valid in chunks:
        keys = _limit_probe_keys(chunk_global, generator)
        if path == "metadata":
            meta = _make_meta_tensors(mesh_device, kv_actual_global=start, slot_idx=0)
            position = dict(valid_global=_make_scalar_tensor(mesh_device, valid))
        else:
            meta = ()
            position = dict(slot_idx=0, kv_actual_global=start, valid_global=valid)
        common = dict(layer_idx=layer, num_layers=num_layers, cluster_axis=sp_axis, tp_axis=tp_axis, **position)
        encoded = to_device(keys.float().clamp(-FOLDED_KEY_LIMIT, FOLDED_KEY_LIMIT), ttnn.bfloat4_b)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(reference_cache, encoded, *meta, **common)
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            limited_cache, to_device(keys, ttnn.bfloat16), *meta, **common, key_limit=FOLDED_KEY_LIMIT
        )

    expected = _cache_rows(reference_cache, mesh_device, sp_axis, tp_axis)
    got = _cache_rows(limited_cache, mesh_device, sp_axis, tp_axis)
    written = expected[..., -1] != 0
    assert int(written.sum()) == sum(-(-end // ttnn.TILE_SIZE) * ttnn.TILE_SIZE - start for start, end in chunks)
    assert (got[..., -1][written] == 1).all()
    differing = (got != expected).nonzero()
    assert differing.numel() == 0, f"{len(differing)} key values differ, first at {differing[0].tolist()}"


@pytest.mark.parametrize("mesh_device", [pytest.param((1, 1), id="1x1")], indirect=True)
@pytest.mark.parametrize(
    "key_limit, input_dtype, cache_dtype, message",
    [
        (0.0, ttnn.bfloat16, ttnn.bfloat4_b, "positive and finite"),
        (float("inf"), ttnn.bfloat16, ttnn.bfloat4_b, "positive and finite"),
        (FOLDED_KEY_LIMIT, ttnn.bfloat16, ttnn.bfloat8_b, "key_limit takes a TILE BFLOAT16 input"),
        (FOLDED_KEY_LIMIT, ttnn.bfloat4_b, ttnn.bfloat4_b, "key_limit takes a TILE BFLOAT16 input"),
        (None, ttnn.bfloat16, ttnn.bfloat4_b, "cache and input dtype must match"),
    ],
    ids=["zero", "infinite", "bfp8_cache", "bfp4_input", "no_limit"],
)
def test_update_padded_kv_cache_key_limit_rejects(
    mesh_device, key_limit, input_dtype, cache_dtype, message, expect_error
):
    cache = init_kvpe_cache(
        kvpe_cache_head_dim=INDEX_KEY_DIM,
        mesh_device=mesh_device,
        seq_len=ttnn.TILE_SIZE,
        mesh_shape=[1, 1],
        sp_axis=0,
        num_kvpe_cache_layers=1,
        dtype=cache_dtype,
    )
    keys = ttnn.from_torch(
        torch.ones(1, 1, ttnn.TILE_SIZE, INDEX_KEY_DIM),
        device=mesh_device,
        dtype=input_dtype,
        layout=ttnn.TILE_LAYOUT,
    )
    with expect_error(RuntimeError, message):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            cache, keys, slot_idx=0, kv_actual_global=0, layer_idx=0, num_layers=1, cluster_axis=0, key_limit=key_limit
        )
