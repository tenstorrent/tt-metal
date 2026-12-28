# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the ttnn.experimental.indexer_fused tests.

Provides:
- Geometry: SP / TP coordinates of a mesh device, derived_shapes, cell_feasible, chunk_schedule.
- pytorch_indexer_fused: reference (pure torch, fp32) of one chunk — the q heads and head weights of every device,
  and the key row every SP chip computes for each global position it carries.
- Block-cyclic cache model: where a position lands in a TP-deduplicated index cache (cache_writes).
- create_ttnn_input_tensor / create_ttnn_replicated / create_rope_tables / create_index_cache / create_position:
  the torch -> mesh chokepoints, each building its tensor the way the models do.
- IndexerCase: one cell's host data, device tensors and reference; run_indexer_fused is the entry point.
- CheckOutputError / check_outputs / check_cache / TOLERANCES.

Data convention: a "stacked" host tensor has shape (R, C, *shape) where (R, C) is the mesh shape and
stacked[r, c] is what device (r, c) holds. Device (r, c) has SP index s = (r, c)[sp_axis] and TP index
t = (r, c)[tp_axis], tp_axis = 1 - sp_axis.
"""

from __future__ import annotations

import torch
import ttnn

import functools
import os
import re
from contextlib import nullcontext as oom_guard

indexer_fused = ttnn.experimental.indexer_fused


D = 128  # index head dim = the cache row width
ROPE_DIM = 64  # rotated channels of every key row / query head (the first 64)
ROPE_BASE = 10000.0
TILE = 32

# The cache holds NUM_USERS x NUM_LAYERS slots (users outer, layers inner); every cell writes slot
# (SLOT, LAYER), so a write to the wrong slot or layer lands on rows that must stay untouched.
NUM_USERS, NUM_LAYERS = 2, 2
SLOT, LAYER = 1, 1
# Cache capacity and RoPE table length, in global chunks. The table carries one chunk of tail slack past the cache
# (as RotarySetup.get_rope_tensors_indexed(tail_slack=True)).
CACHE_CHUNKS, ROPE_CHUNKS = 3, 4
# Chunk 2 of the schedule ends this many tokens short of its slab: a partial chunk whose end is not tile-aligned.
PARTIAL_TAIL = 48


# --- Cluster topology ----

FABRIC_CONFIG = ttnn.FabricConfig.FABRIC_2D_TORUS_XY

# Each model's production fabric packet payload in bytes: what models/demos/deepseek_v3_d_p/tests/fabric_profiles.py's
# model_fabric_payload gives it (its MoE block's). Inlined: ttnn unit tests do not import the model packages.
MODEL_FABRIC_PAYLOAD = {"kimi_k3_1": 7232, "glm_5_3": 6208}


def model_fabric_payload(model):
    return MODEL_FABRIC_PAYLOAD[model]


# Mesh axes each 2D fabric wraps (0 = rows / Y, 1 = cols / X): a Ring along any other axis is not what the
# fabric was opened for (models/demos/deepseek_v3_d_p/tt/tt_ccl.py per_axis_topology).
FABRIC_WRAP_AXES = {
    ttnn.FabricConfig.FABRIC_2D: (),
    ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
}


def tp_axis_of(sp_axis):
    return 1 - sp_axis


@functools.lru_cache(maxsize=1)
def system_mesh_shape():
    """(rows, cols) of the live system mesh, read without opening a device."""
    shape = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape()
    return tuple(shape[i] for i in range(shape.dims()))


# Known torus-wired systems when no mesh-graph descriptor is pinned. A BH or
# WH Galaxy has wrap links on both axes; QuietBox / LoudBox / T3K do not.
_KNOWN_WRAP_AXES = {
    (8, 4): (0, 1),
    (4, 8): (0, 1),
}


@functools.lru_cache(maxsize=1)
def wrap_axes():
    """Mesh axes whose ends are physically linked (usable as a torus ring).

    Read from the mesh-graph descriptor pinned via TT_MESH_GRAPH_DESC_PATH
    (`dim_types: [ ..., RING ]`) when set, else from _KNOWN_WRAP_AXES.
    """
    path = os.environ.get("TT_MESH_GRAPH_DESC_PATH")
    if path and os.path.exists(path):
        text = open(path).read()
        m = re.search(r"device_topology\s*\{[^}]*dim_types:\s*\[([^\]]*)\]", text)
        if not m:
            return ()
        kinds = [k.strip() for k in m.group(1).split(",")]
        return tuple(i for i, k in enumerate(kinds) if k == "RING")
    return _KNOWN_WRAP_AXES.get(system_mesh_shape(), ())


def expected_topology(tp_axis, mesh_shape=None, fabric_config=FABRIC_CONFIG):
    """The TP topology the open fabric gives along tp_axis (ccl get_axis_topology), as the op derives it: Ring needs a
    group of 3 or more, a wrap along tp_axis on this cluster (a physical wrap link, or the box's snake ring opened as
    one of ring_mock_meshes()) and a fabric that wraps tp_axis; else Linear. For ops that still take a topology (the
    unfused chain) and for picking a TP ring of 4."""
    shape = mesh_shape or system_mesh_shape()
    closes = tp_axis in wrap_axes() or (tuple(shape), tp_axis) in ring_mock_meshes()
    if shape[tp_axis] >= 3 and closes and tp_axis in FABRIC_WRAP_AXES[fabric_config]:
        return ttnn.Topology.Ring
    return ttnn.Topology.Linear


def ring_mock_meshes():
    """Ring stand-ins on a cluster WITHOUT wrap links: [(mesh_shape, tp_axis)].

    A Galaxy has real per-axis rings. A box without wrap links can still close a ring over ALL
    its devices: an R x C grid with an even side has a Hamiltonian snake cycle, and opening the
    mesh as 1 x RC (or RC x 1) under FABRIC_2D_TORUS_XY maps onto it (a QuietBox 2x2 is
    physically a 4-cycle). The whole mesh is then ONE TP group and the SP axis has extent 1.
    """
    rows, cols = system_mesh_shape()
    if wrap_axes() or rows < 2 or cols < 2 or (rows % 2 and cols % 2):
        return []
    n = rows * cols
    return [((1, n), 1), ((n, 1), 0)]


# --- Geometry -------------------------------------------------------------


def group_sizes(mesh_shape, sp_axis):
    """(sp, tp): the SP extent and the TP group size of the mesh."""
    return mesh_shape[sp_axis], mesh_shape[tp_axis_of(sp_axis)]


def sp_tp_of(r, c, sp_axis):
    return (r, c)[sp_axis], (r, c)[tp_axis_of(sp_axis)]


def device_of(s, t, sp_axis):
    return (s, t) if sp_axis == 0 else (t, s)


def derived_shapes(inputs, G):
    """Every per-device operand / output shape of a case, for TP group size G."""
    (_, _, S, Hs), (Q, HD) = inputs
    H = HD // D
    return {
        "hidden_states": (1, 1, S, Hs),
        "qr": (1, 1, S // G, Q),
        "wk": (Hs, D),
        "wq_b": (Q, HD),
        "weights_proj": (Hs, H),
        "q": (1, H, S // G, D),
        "weights": (1, 1, S // G, H),
    }


def cell_feasible(inputs, axes, mesh_shape=None):
    """None if this cluster can run the cell, else why not: a TP group of 2 or more, and the sequence splitting into
    whole tiles per TP rank."""
    mesh_shape = tuple(mesh_shape or system_mesh_shape())
    _, G = group_sizes(mesh_shape, axes["sp_axis"])
    if G < 2:
        return f"tp_axis={tp_axis_of(axes['sp_axis'])} has size {G}; nothing to reduce"
    S = inputs[0][2]
    if S % (TILE * G):
        return f"{S} rows per SP chip do not split into whole tiles over a TP group of {G}"
    return None


def chunk_schedule(chunk_global):
    """The three chunks every cell writes, as (kv_actual_global, valid_global) in global tokens:
    0. the first chunk: aligned start, full;
    1. the next chunk, partial: valid_global ends PARTIAL_TAIL tokens short of the slab (not tile-aligned), so only
       ceil32(valid_global) is written and the slab's pad tail must stay untouched;
    2. a multi-turn continuation: it starts at the previous chunk's tile-aligned prefix (floor32(valid_global)), which
       is not chunk-aligned, so every SP chip's write is rotated; full.
    Production prefill (models/demos/common/prefill/runners/prefill_producer.py) issues exactly these three kinds."""
    first = (0, chunk_global)
    partial = (chunk_global, 2 * chunk_global - PARTIAL_TAIL)
    start = partial[1] // TILE * TILE
    return [first, partial, (start, start + chunk_global)]


def rotated_chip_positions(kv_actual, sp, chunk_local):
    """[sp, chunk_local]: the global position carried by each SP chip's input row, after the KV-pad-aware rotation
    update_padded_kv_cache / rotary_embedding_indexed apply (their update_idxt math)."""
    C = chunk_local
    CG = sp * C
    boundary_slab = kv_actual // CG
    boundary_chip = (kv_actual // C) % sp
    boundary_offset = kv_actual % C
    positions = torch.empty((sp, C), dtype=torch.long)
    rows = torch.arange(C)
    for c in range(sp):
        if c < boundary_chip:
            update_idxt = (boundary_slab + 1) * C
        elif c == boundary_chip:
            update_idxt = boundary_slab * C + boundary_offset
        else:
            update_idxt = boundary_slab * C
        lr = update_idxt + rows
        positions[c] = (lr // C) * CG + c * C + (lr % C)
    return positions


def cache_location(pos, sp, tp, chunk_global):
    """(stripe, local row) of global positions in a TP-deduplicated block-cyclic cache: sp*tp stripes of
    chunk_global / (sp*tp) rows per chunk; device (s, t) holds stripe s*tp + t."""
    w = chunk_global // (sp * tp)
    return (pos % chunk_global) // w, (pos // chunk_global) * w + pos % w


# --- Reference ------------------------------------------------------------


def rope_tables(num_positions):
    """Natural-order cos / sin [num_positions, ROPE_DIM], interleaved pairs [t1, t1, t2, t2, ...], bf16-rounded (the
    values the device holds)."""
    inv = ROPE_BASE ** (-torch.arange(0, ROPE_DIM, 2, dtype=torch.float64) / ROPE_DIM)
    ang = torch.arange(num_positions, dtype=torch.float64)[:, None] * inv[None, :]
    cos = torch.cos(ang).repeat_interleave(2, dim=-1)
    sin = torch.sin(ang).repeat_interleave(2, dim=-1)
    return cos.to(torch.bfloat16), sin.to(torch.bfloat16)


def apply_rope(x, pos, cos, sin):
    """Interleaved RoPE on the first ROPE_DIM channels of x [..., n, D] at positions pos [n]: pairs (2i, 2i+1) rotate
    as (x0*c - x1*s, x1*c + x0*s), the rest pass through (rotary_embedding_indexed with rotary_dim=64)."""
    c = cos[pos].to(torch.float32)
    s = sin[pos].to(torch.float32)
    pe = x[..., :ROPE_DIM]
    rot = torch.stack((-pe[..., 1::2], pe[..., 0::2]), dim=-1).flatten(-2)
    return torch.cat((pe * c + rot * s, x[..., ROPE_DIM:]), dim=-1)


def hadamard(dim=D):
    """The Sylvester-order orthonormal Hadamard matrix the GLM / DeepSeek indexers rotate keys and queries with."""
    m = torch.ones(1, 1)
    while m.shape[0] < dim:
        m = torch.cat((torch.cat((m, m), dim=1), torch.cat((m, -m), dim=1)), dim=0)
    return (m * dim**-0.5).to(torch.bfloat16)


def random_orthogonal(dim=D, seed=0):
    """A random orthonormal matrix (QR of a Gaussian one, signs fixed): not symmetric, unlike the Sylvester Hadamard, so
    a case with it tells the rotation from its transpose and catches a rotation the op ignores."""
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).to(torch.bfloat16)


def pytorch_indexer_fused(
    hidden,
    qr,
    wk,
    k_norm_weight,
    k_norm_bias,
    wq_b,
    weights_proj,
    *,
    sp_axis,
    kv_actual,
    epsilon,
    rope=None,
    rotation=None,
    query_rotation=None,
    projected_q=None,
):
    """Reference of one chunk.

    ORACLE RULE — pure torch, MUST NOT call any ttnn op. Stacked inputs (R, C, ...): hidden (1, 1, S, Hs) and qr
    (1, 1, S/G, Q) per device; wk (Hs, D) and weights_proj (Hs, H) per device (TP rank t's slice of the hidden dim);
    wq_b (Q, H*D), the k_norm affine (D,) and rotation (D, D) logical, the same on every device. rope = (cos, sin)
    natural-order tables or None.

    For each SP index s (the TP group of devices (s, 0..G-1)), in fp32:
        k   = layer_norm(sum_t hidden[s,t] @ wk[s,t]) over D with the affine; then rope at the chip's positions and
              @ rotation when given. Row r of k is the key of global position pos[s][r].
        w   = sum_t hidden[s,t] @ weights_proj[s,t]; device (s, t) gets rows t*S/G .. (t+1)*S/G.
        q   = qr[s,t] @ wq_b split into H heads of D (head h = columns h*D .. (h+1)*D), (1, H, S/G, D); rope at the
              positions of rows t*S/G .. of chip s, then @ rotation, when given.
        With projected_q, qr @ wq_b instead supplies SSMax factors. NoPE queries already include the rotation.
    Returns (q stacked, weights stacked, keys = {s: (positions [S], k [S, D])}).
    """
    R, C = hidden.shape[:2]
    sp, G = group_sizes((R, C), sp_axis)
    S = hidden.shape[-2]
    r = S // G
    H = weights_proj.shape[-1]
    positions = rotated_chip_positions(kv_actual, sp, S)
    gamma, beta = k_norm_weight.float(), k_norm_bias.float()
    wq = wq_b.float()
    rot = None if rotation is None else rotation.float()
    query_rot = rot if query_rotation is None else query_rotation.float()
    q_out = torch.empty((R, C, 1, H, r, D), dtype=torch.float32)
    w_out = torch.empty((R, C, 1, 1, r, H), dtype=torch.float32)
    keys = {}
    for s in range(sp):
        devs = [device_of(s, t, sp_axis) for t in range(G)]
        k = sum(hidden[d][0, 0].float() @ wk[d].float() for d in devs)
        k = torch.nn.functional.layer_norm(k, (D,), gamma, beta, eps=epsilon)
        if rope is not None:
            k = apply_rope(k, positions[s], *rope)
        if rot is not None:
            k = k @ rot
        keys[s] = (positions[s], k)
        wsum = sum(hidden[d][0, 0].float() @ weights_proj[d].float() for d in devs)
        for t, d in enumerate(devs):
            rows = slice(t * r, (t + 1) * r)
            w_out[d][0, 0] = wsum[rows]
            q = qr[d][0, 0].float() @ wq
            if projected_q is not None:
                q = projected_q[d][0, 0].float() * q
            q = q.reshape(r, H, D).permute(1, 0, 2)
            if rope is not None:
                q = apply_rope(q, positions[s][rows], *rope)
            if rot is not None and (rope is not None or projected_q is None):
                q = q @ query_rot
            q_out[d][0] = q
    return q_out, w_out, keys


def cache_writes(keys, *, sp_axis, mesh_shape, kv_actual, valid_global):
    """{(r, c): (local rows [n], key rows [n, D])}: what a chunk writes into each device's slot of the cache.

    Every position in [kv_actual, ceil32(valid_global)) is written (the tile holding the last real token is written
    whole); a position lands on the device whose stripe holds it. Everything else on every device stays as it was."""
    sp, G = group_sizes(mesh_shape, sp_axis)
    write_end = -(-valid_global // TILE) * TILE
    writes = {}
    for s, (pos, k) in keys.items():
        S = pos.shape[0]
        mask = (pos >= kv_actual) & (pos < write_end)
        p, vals = pos[mask], k[mask]
        stripe, row = cache_location(p, sp, G, sp * S)
        t = stripe - s * G
        assert bool(((t >= 0) & (t < G)).all()), f"SP chip {s} carries a position outside its stripes"
        for tt in range(G):
            sel = t == tt
            writes[device_of(s, tt, sp_axis)] = (row[sel], vals[sel])
    return writes


# --- Tensor helpers --------------------------------------------------------


def _global_of(stacked):
    rows = stacked.shape[0]
    return torch.cat([torch.cat(list(stacked[r]), dim=1) for r in range(rows)], dim=0)


def _stacked_mapper(mesh_device):
    return ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=tuple(mesh_device.shape))


def create_ttnn_input_tensor(stacked, mesh_device, *, dtype, layout=ttnn.TILE_LAYOUT, memory_config=None, tile=None):
    """Single chokepoint for a stacked (R, C, *shape) torch tensor -> mesh tensor: device (r, c) receives
    stacked[r, c]. Don't bypass this with `ttnn.from_torch(...)` in test code."""
    assert tuple(stacked.shape[:2]) == tuple(mesh_device.shape), f"stacked {tuple(stacked.shape[:2])} vs mesh"
    return ttnn.from_torch(
        _global_of(stacked),
        dtype=dtype,
        layout=layout,
        tile=tile,
        device=mesh_device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=_stacked_mapper(mesh_device),
    )


def host_input_tensor(stacked, mesh_device, *, dtype, layout=ttnn.TILE_LAYOUT):
    """The same mapping as create_ttnn_input_tensor, left on host: the source of a copy_host_to_device_tensor that
    refills a device tensor in place (new chunk data, same buffer — as a traced model does)."""
    return ttnn.from_torch(_global_of(stacked), dtype=dtype, layout=layout, mesh_mapper=_stacked_mapper(mesh_device))


def create_ttnn_replicated(t, mesh_device, *, dtype, layout=ttnn.TILE_LAYOUT):
    """A logical tensor replicated on every device (wq_b, the k_norm affine, the rotation), as the models load it."""
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def create_rope_tables(cos, sin, mesh_device, *, sp_axis, chunk_local):
    """The models' indexed RoPE tensors (RotarySetup.get_rope_tensors_indexed): natural-order cos / sin reordered
    block-cyclically by chunk_local (SP chip c's contiguous shard holds blocks c, c+sp, ...), SP-sharded on dim 2 along
    sp_axis, replicated along the TP axis; plus the one-tile rotation transformation matrix, replicated."""
    sp, _ = group_sizes(tuple(mesh_device.shape), sp_axis)
    n = cos.shape[0]
    blocks = n // chunk_local
    order = torch.cat(
        [torch.arange(b * chunk_local, (b + 1) * chunk_local) for c in range(sp) for b in range(c, blocks, sp)]
    )
    dims = [None, None]
    dims[sp_axis] = 2
    mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=dims, mesh_shape=tuple(mesh_device.shape))

    def table(x):
        return ttnn.from_torch(
            x[order].reshape(1, 1, n, ROPE_DIM),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )

    trans = torch.zeros(1, 1, TILE, TILE)
    trans[..., torch.arange(0, TILE, 2), torch.arange(1, TILE, 2)] = 1
    trans[..., torch.arange(1, TILE, 2), torch.arange(0, TILE, 2)] = -1
    return {
        "cos_matrix": table(cos),
        "sin_matrix": table(sin),
        "trans_matrix": create_ttnn_replicated(trans, mesh_device, dtype=ttnn.bfloat16),
    }


def index_cache_memory_config(mesh_device):
    """The index cache's placement (models/demos/deepseek_v3_d_p/utils/kv_cache_utils.py init_kvpe_cache): DRAM,
    ND-sharded in 32-token pages round-robin over every DRAM bank."""
    banks = mesh_device.dram_grid_size().x
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    spec = ttnn.NdShardSpec(
        shard_shape=[1, 1, TILE, D],
        grid=grid,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
    )
    return ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM, nd_shard_spec=spec)


def create_index_cache(stacked, mesh_device, dtype=ttnn.bfloat8_b):
    """A TP-deduplicated index cache holding `stacked` (R, C, NUM_USERS*NUM_LAYERS, 1, rows, D), block-float TILE,
    placed and labelled as init_kvpe_cache(tp_axis=...) does: dim 2 sharded across both mesh axes."""
    cache = create_ttnn_input_tensor(
        stacked, mesh_device, dtype=dtype, memory_config=index_cache_memory_config(mesh_device)
    )
    dist = ttnn.MeshShape(*tuple(mesh_device.shape))
    coords = [ttnn.MeshCoordinate([c[i] for i in range(c.dims())]) for c in ttnn.MeshCoordinateRange(dist)]
    cache.update_tensor_topology(ttnn.TensorTopology(dist, [ttnn.PlacementShard(2), ttnn.PlacementShard(2)], coords))
    return cache


def _position_host(value, mesh_device):
    return ttnn.from_torch(
        torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def create_position(value, mesh_device):
    """A per-chunk scalar as the traced models pass it (rope.ChunkMetadata): a 1-element uint32 [1, 1, 1, 1]
    ROW_MAJOR DRAM tensor, replicated, read on-device."""
    return ttnn.to_device(_position_host(value, mesh_device), mesh_device, ttnn.DRAM_MEMORY_CONFIG)


def set_position(tensor, value, mesh_device):
    """Rewrite a position tensor in place (write_chunk_metadata): same buffer, new value."""
    ttnn.copy_host_to_device_tensor(_position_host(value, mesh_device), tensor)


def create_ready_semaphore(mesh_device, cores=None):
    """indexer_fused's ready_semaphore as a model's CCL setup makes it: a plain global semaphore on the full worker grid
    (or `cores`), in L1_SMALL when the mesh has any, zeroed on every chip before the first call."""
    if cores is None:
        grid = mesh_device.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    l1_small = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1_SMALL).total_bytes_per_bank > 0
    buffer_type = ttnn.BufferType.L1_SMALL if l1_small else ttnn.BufferType.L1
    semaphore = ttnn.create_global_semaphore(mesh_device, cores, 0, buffer_type)
    ttnn.synchronize_device(mesh_device)
    return semaphore


def quantize_like_device(t, dtype):
    """The tensor as the device will hold it (block-float rounding), so the reference measures the op, not the input
    format."""
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        flat = t.reshape(-1, t.shape[-1])
        return (
            ttnn.to_torch(ttnn.from_torch(flat, dtype=dtype, layout=ttnn.TILE_LAYOUT))
            .reshape(t.shape)
            .to(torch.bfloat16)
        )
    return t.to(torch.bfloat16)


def device_torch(tensor, mesh_shape):
    """{(r, c): torch tensor} of a mesh tensor, one entry per device in row-major mesh order."""
    cols = mesh_shape[1]
    return {divmod(i, cols): ttnn.to_torch(t) for i, t in enumerate(ttnn.get_device_tensors(tensor))}


# --- Tolerances and severity ---------------------------------------------

# (pcc, rel-RMS) per output dtype: bfloat8_b for the q heads and the cache rows, bfloat16 for the head weights; keyed
# by (dtype, fp32_dest_acc_en), or dtype alone. Every limit is 1.5x the error of the unfused production chain
# (matmul + all_reduce + layer_norm [+ rotary_embedding_indexed + rotation matmul] + update_padded_kv_cache;
# linear + nlp_create_qkv_heads [+ rope + rotation]; matmul_reduce_scatter_prefill) on the same inputs, worst over
# Kimi K3.1 (640 and 2560 rows), GLM-5.3 and DeepSeek-V3.2 at 640 rows, both weight dtypes, HiFi2, measured
# 2026-11-27 on qb2-120-p02t03 (2x2 mesh):
#   bfloat8_b outputs, bf16 DEST:  PCC 0.99988, rel-RMS 0.0159      fp32 DEST: PCC 0.99994, rel-RMS 0.0116
#   bfloat16 head weights:         PCC 0.99999, rel-RMS 0.0047 (either DEST width)
# The shared defaults (rel-RMS 0.13) would let an op 8x less precise than today's pass.
TOLERANCES = {
    (ttnn.bfloat8_b, False): (0.9995, 0.024),
    (ttnn.bfloat8_b, True): (0.9997, 0.018),
    ttnn.bfloat16: (0.9998, 0.007),
}
BUG_PCC_FLOOR = 0.9
BUG_FACTOR = 3.0


def _tolerance_for(dtype, fp32_dest_acc_en):
    for key in ((dtype, fp32_dest_acc_en), dtype):
        if key in TOLERANCES:
            return TOLERANCES[key]
    raise KeyError(f"no tolerance for {dtype}, fp32_dest_acc_en={fp32_dest_acc_en}")


class CheckOutputError(AssertionError):
    """Raised on a numerical / shape / dtype / placement miss; the message carries `severity=<precision|bug>`."""

    def __init__(self, *, severity, pcc, rms, pcc_target, rms_target, has_inf, has_nan, extra=""):
        self.severity = severity
        self.pcc = pcc
        self.rms = rms
        msg = (
            f"CheckOutputError severity={severity} "
            f"pcc={pcc:.6f} (target {pcc_target}) "
            f"rel_rms={rms:.6f} (target {rms_target}) "
            f"inf={has_inf} nan={has_nan}"
        )
        if extra:
            msg += f" {extra}"
        super().__init__(msg)


def _contract_bug(extra):
    return CheckOutputError(
        severity="bug",
        pcc=0.0,
        rms=float("inf"),
        pcc_target=None,
        rms_target=None,
        has_inf=False,
        has_nan=False,
        extra=extra,
    )


def _pcc_rel_rms(actual, expected):
    a, e = actual.flatten().double(), expected.flatten().double()
    ac, ec = a - a.mean(), e - e.mean()
    num = (ac * ec).sum()
    den = ac.norm() * ec.norm()
    pcc = (num / den).item() if den > 1e-30 else (1.0 if num.abs() < 1e-30 else 0.0)
    ref_rms = (e**2).mean().sqrt().item()
    rms = ((a - e) ** 2).mean().sqrt().item() / max(ref_rms, 1e-30)
    return pcc, rms


class _Worst:
    """The worst (lowest PCC) failing comparison across devices and outputs; one device or output that is wrong must
    not be averaged away by the rest."""

    def __init__(self, tolerance, extras):
        self.pcc_target = extras.get("pcc_threshold") or tolerance[0]
        self.rms_target = extras.get("rel_rms_threshold") or tolerance[1]
        self.worst = None

    def add(self, actual, expected, where):
        has_inf = bool(torch.isinf(actual).any())
        has_nan = bool(torch.isnan(actual).any())
        pcc, rms = _pcc_rel_rms(actual, expected)
        if pcc >= self.pcc_target and rms <= self.rms_target and not has_inf and not has_nan:
            return
        if self.worst is None or (pcc, -rms) < (self.worst[0], -self.worst[1]):
            self.worst = (pcc, rms, has_inf, has_nan, where)

    def raise_if_failed(self):
        if self.worst is None:
            return
        pcc, rms, has_inf, has_nan, where = self.worst
        bug = has_inf or has_nan or pcc <= BUG_PCC_FLOOR or rms > BUG_FACTOR * self.rms_target
        raise CheckOutputError(
            severity="bug" if bug else "precision",
            pcc=pcc,
            rms=rms,
            pcc_target=self.pcc_target,
            rms_target=self.rms_target,
            has_inf=has_inf,
            has_nan=has_nan,
            extra=where,
        )


def _check_contract(name, tensor, *, shape, dtype, layout, mesh_shape):
    if not isinstance(tensor, ttnn.Tensor):
        raise _contract_bug(f"{name}: expected a ttnn.Tensor, got {type(tensor).__name__}")
    if list(tensor.shape) != list(shape):
        raise _contract_bug(f"{name}: shape_mismatch: got {list(tensor.shape)} expected {list(shape)}")
    if tensor.dtype != dtype:
        raise _contract_bug(f"{name}: dtype_mismatch: got {tensor.dtype} expected {dtype}")
    if tensor.layout != layout:
        raise _contract_bug(f"{name}: layout_mismatch: got {tensor.layout} expected {layout}")
    n = len(ttnn.get_device_tensors(tensor))
    if n != mesh_shape[0] * mesh_shape[1]:
        raise _contract_bug(f"{name}: device_count_mismatch: got {n} expected {mesh_shape[0] * mesh_shape[1]}")


def check_outputs(output, q_expected, w_expected, *, shapes, mesh_shape, fp32_dest_acc_en, extras, chunk):
    """Validate the (q, weights) pair on every device. q: (1, H, S/G, D) bfloat8_b TILE in DRAM (the score op writes
    its logits where q is); weights: (1, 1, S/G, H) bfloat16 TILE. Each device and output is scored on its own; the
    worst decides."""
    if not isinstance(output, (tuple, list)) or len(output) != 2:
        raise _contract_bug(f"chunk {chunk}: expected a (q, weights) pair, got {type(output).__name__}")
    q, w = output
    _check_contract("q", q, shape=shapes["q"], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, mesh_shape=mesh_shape)
    _check_contract(
        "weights", w, shape=shapes["weights"], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_shape=mesh_shape
    )
    if q.memory_config().buffer_type != ttnn.BufferType.DRAM:
        raise _contract_bug(f"q: placement_mismatch: got {q.memory_config()} expected DRAM")
    for name, tensor, expected, dtype in (
        ("q", q, q_expected, ttnn.bfloat8_b),
        ("weights", w, w_expected, ttnn.bfloat16),
    ):
        worst = _Worst(_tolerance_for(dtype, fp32_dest_acc_en), extras)
        for (r, c), actual in device_torch(tensor, mesh_shape).items():
            worst.add(actual.float(), expected[r, c], f"chunk={chunk} output={name} worst_device=({r},{c})")
        worst.raise_if_failed()


def check_cache(after, before, writes, *, slot, layer, fp32_dest_acc_en, extras, chunk, exact=False):
    """Validate one chunk's cache write on every device.

    after / before: {(r, c): (NUM_USERS*NUM_LAYERS, 1, rows, D)} read back after and before the call. Rows the chunk
    writes (writes[(r, c)], cache batch slot * NUM_LAYERS + layer) are graded against the reference keys, to which they
    must be equal if `exact`; every other element on the device — other slots and layers, positions before kv_actual_global, the pad tail past
    ceil32(valid_global) — must be bit-identical to what it held before the call."""
    b = slot * NUM_LAYERS + layer
    worst = _Worst(_tolerance_for(ttnn.bfloat8_b, fp32_dest_acc_en), extras)
    for dev, cur in after.items():
        prev = before[dev]
        rows, vals = writes.get(dev, (torch.empty(0, dtype=torch.long), torch.empty(0, D)))
        mask = torch.zeros(cur.shape[:-1], dtype=torch.bool)
        mask[b, 0, rows] = True
        changed = (cur != prev).any(dim=-1) & ~mask
        if bool(changed.any()):
            n = int(changed.sum())
            first = tuple(int(i) for i in changed.nonzero()[0])
            raise _contract_bug(
                f"chunk={chunk} stray_write: {n} cache rows outside the written window changed on "
                f"device {dev}, first at (slot*layers+layer, 0, row) = {first}"
            )
        if exact:
            wrong = (cur[b, 0, rows] != vals).nonzero()
            if wrong.numel():
                raise _contract_bug(
                    f"chunk={chunk} output=cache device={dev}: {len(wrong)} of {vals.numel()} values differ, first at "
                    f"(written row, column) = {tuple(wrong[0].tolist())}"
                )
        elif rows.numel():
            worst.add(cur[b, 0, rows].float(), vals, f"chunk={chunk} output=cache worst_device={dev}")
    worst.raise_if_failed()


# --- The case --------------------------------------------------------------


def _randn(shape, seed, scale=1.0, offset=0.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float32) * scale + offset


class IndexerCase:
    """One cell: host data, device tensors and the reference, for the chunk schedule (chunk_schedule).

    Weights stay fixed for the cell; every chunk refills hidden_states / qr in place with new data and rewrites the
    three position tensors in place, as a traced model does between chunks."""

    def __init__(
        self,
        inputs,
        *,
        dtype,
        weight_dtype,
        layout,
        variant,
        fp32_dest_acc_en,
        sp_axis,
        num_links,
        mesh_device,
        extras=None,
        op=indexer_fused,
    ):
        self.extras = extras or {}
        self.mesh = mesh_device
        self.mesh_shape = tuple(mesh_device.shape)
        self.sp_axis, self.tp_axis = sp_axis, tp_axis_of(sp_axis)
        self.sp, self.G = group_sizes(self.mesh_shape, sp_axis)
        self.dtype, self.layout, self.weight_dtype = dtype, layout, weight_dtype
        self.fp32_dest_acc_en = fp32_dest_acc_en
        self.op = op
        self.shapes = derived_shapes(inputs, self.G)
        R, C = self.mesh_shape
        S, Hs = self.shapes["hidden_states"][2:]
        Q, HD = self.shapes["wq_b"]
        H = HD // D
        self.S = S
        self.chunk_global = self.sp * S
        self.schedule = chunk_schedule(self.chunk_global)
        self.seed = self.extras.get("seed", 0)
        self.slot = self.extras.get("slot", SLOT)
        self.layer = self.extras.get("layer", LAYER)
        self.key_limit = self.extras.get("key_limit")
        cache_dtype = self.extras.get("cache_dtype", ttnn.bfloat8_b)
        # NoPE (Kimi K3.1) normalizes keys with its rms_norm_eps; GLM-5.3 / DeepSeek-V3.2 with 1e-6.
        self.epsilon = self.extras.get("epsilon", 1e-5 if variant == "nope" else 1e-6)

        # TP slices of the hidden dim: wk / weights_proj differ per TP rank and repeat along SP, as the models shard
        # them. The 1 / sqrt(G * Hs) scale keeps each group sum near unit scale.
        def tp_sliced(shape, seed, scale):
            per_rank = [_randn(shape, seed + t, scale) for t in range(self.G)]
            out = torch.empty((R, C, *shape))
            for r in range(R):
                for c in range(C):
                    out[r, c] = per_rank[sp_tp_of(r, c, sp_axis)[1]]
            return out

        wscale = (self.G * Hs) ** -0.5
        self.wk = quantize_like_device(tp_sliced((Hs, D), self.seed + 100, wscale), weight_dtype)
        self.weights_proj = quantize_like_device(tp_sliced((Hs, H), self.seed + 200, wscale), ttnn.bfloat16)
        self.wq_b = quantize_like_device(_randn((Q, HD), self.seed + 300, Q**-0.5), weight_dtype)
        self.k_norm_weight = _randn((D,), self.seed + 400, 0.1, 1.0).to(torch.bfloat16)
        self.k_norm_bias = _randn((D,), self.seed + 401, 0.1).to(torch.bfloat16)

        self.rope = None
        self.rotation = None
        self.query_rotation = None
        if variant == "rope_hadamard":
            self.rope = rope_tables(ROPE_CHUNKS * self.chunk_global)
            self.rotation = (
                random_orthogonal(seed=self.seed + 600) if self.extras.get("rotation") == "orthogonal" else hadamard()
            )
            if self.extras.get("query_rotation") == "orthogonal":
                self.query_rotation = random_orthogonal(seed=self.seed + 601)
        elif variant == "nope_hadamard":
            self.rotation = hadamard()
        elif variant != "nope":
            raise ValueError(f"unknown variant {variant!r}")

        rows_local = CACHE_CHUNKS * self.chunk_global // (self.sp * self.G)
        cache_init = quantize_like_device(
            _randn((R, C, NUM_USERS * NUM_LAYERS, 1, rows_local, D), self.seed + 500), cache_dtype
        )

        self.ready_semaphore = create_ready_semaphore(mesh_device)
        self.hidden = self._hidden(0)
        self.qr = self._qr(0)
        with oom_guard("inputs"):
            self.tt_hidden = create_ttnn_input_tensor(self.hidden, mesh_device, dtype=dtype, layout=layout)
            self.tt_qr = create_ttnn_input_tensor(self.qr, mesh_device, dtype=dtype, layout=layout)
            self.tt_wk = create_ttnn_input_tensor(self.wk, mesh_device, dtype=weight_dtype, layout=layout)
            self.tt_weights_proj = create_ttnn_input_tensor(
                self.weights_proj, mesh_device, dtype=ttnn.bfloat16, layout=layout
            )
            self.tt_wq_b = create_ttnn_replicated(self.wq_b, mesh_device, dtype=weight_dtype, layout=layout)
            self.tt_k_norm_weight = create_ttnn_replicated(self.k_norm_weight, mesh_device, dtype=ttnn.bfloat16)
            self.tt_k_norm_bias = create_ttnn_replicated(self.k_norm_bias, mesh_device, dtype=ttnn.bfloat16)
            self.tt_rope = None
            self.tt_rotation = None
            self.tt_query_rotation = None
            if self.rope is not None:
                self._load_rope()
            if self.rotation is not None:
                self._load_rotation()
            if self.query_rotation is not None:
                self.tt_query_rotation = create_ttnn_replicated(
                    self.query_rotation.reshape(1, 1, D, D), mesh_device, dtype=ttnn.bfloat16
                )
            self.tt_cache = create_index_cache(cache_init, mesh_device, cache_dtype)
            kv, valid = self.schedule[0]
            self.tt_slot = create_position(self.slot, mesh_device)
            self.tt_kv_actual = create_position(kv, mesh_device)
            self.tt_valid = create_position(valid, mesh_device)
        self.chunk = 0

        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=self.extras.get("math_fidelity", ttnn.MathFidelity.HiFi2),
            math_approx_mode=False,
            fp32_dest_acc_en=fp32_dest_acc_en,
        )
        self.num_links = num_links

    def _load_rope(self):
        self.tt_rope = create_rope_tables(*self.rope, self.mesh, sp_axis=self.sp_axis, chunk_local=self.S)

    def _load_rotation(self):
        self.tt_rotation = create_ttnn_replicated(self.rotation.reshape(1, 1, D, D), self.mesh, dtype=ttnn.bfloat16)

    def _hidden(self, chunk):
        R, C = self.mesh_shape
        hidden = _randn((R, C, *self.shapes["hidden_states"]), self.seed + 10 * chunk + 1)
        # extras key_row_scale: every 4th row scaled down, so its key row's variance is near scale**2 (a LayerNorm
        # whose epsilon matters there)
        if "key_row_scale" in self.extras:
            hidden[..., ::4, :] *= self.extras["key_row_scale"]
        return hidden.to(torch.bfloat16)

    def _qr(self, chunk):
        R, C = self.mesh_shape
        return _randn((R, C, *self.shapes["qr"]), self.seed + 10 * chunk + 2).to(torch.bfloat16)

    def load_chunk(self, chunk):
        """Refill hidden_states / qr and the positions in place for schedule entry `chunk`."""
        if chunk != self.chunk:
            self.hidden, self.qr = self._hidden(chunk), self._qr(chunk)
            ttnn.copy_host_to_device_tensor(
                host_input_tensor(self.hidden, self.mesh, dtype=self.dtype, layout=self.layout), self.tt_hidden
            )
            ttnn.copy_host_to_device_tensor(
                host_input_tensor(self.qr, self.mesh, dtype=self.dtype, layout=self.layout), self.tt_qr
            )
            kv, valid = self.schedule[chunk]
            set_position(self.tt_kv_actual, kv, self.mesh)
            set_position(self.tt_valid, valid, self.mesh)
            self.chunk = chunk

    def set_data(self, *, hidden=None, qr=None, weights_proj=None, wq_b=None, k_norm=None, rope=None, rotation=None):
        """Replace operands with hand-built data (test_regression.py's exact-integer probes). Stacked shapes as built
        in __init__; wq_b logical (Q, H*D); k_norm the (weight, bias) and rope the (cos, sin) pair."""
        if hidden is not None:
            self.hidden = hidden.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                host_input_tensor(self.hidden, self.mesh, dtype=self.dtype, layout=self.layout), self.tt_hidden
            )
        if qr is not None:
            self.qr = qr.to(torch.bfloat16)
            ttnn.copy_host_to_device_tensor(
                host_input_tensor(self.qr, self.mesh, dtype=self.dtype, layout=self.layout), self.tt_qr
            )
        if weights_proj is not None:
            self.weights_proj = weights_proj.to(torch.bfloat16)
            self.tt_weights_proj = create_ttnn_input_tensor(
                self.weights_proj, self.mesh, dtype=ttnn.bfloat16, layout=self.layout
            )
        if wq_b is not None:
            self.wq_b = quantize_like_device(wq_b, self.weight_dtype)
            self.tt_wq_b = create_ttnn_replicated(self.wq_b, self.mesh, dtype=self.weight_dtype, layout=self.layout)
        if k_norm is not None:
            self.k_norm_weight, self.k_norm_bias = (t.to(torch.bfloat16) for t in k_norm)
            self.tt_k_norm_weight = create_ttnn_replicated(self.k_norm_weight, self.mesh, dtype=ttnn.bfloat16)
            self.tt_k_norm_bias = create_ttnn_replicated(self.k_norm_bias, self.mesh, dtype=ttnn.bfloat16)
        if rope is not None:
            self.rope = tuple(t.to(torch.bfloat16) for t in rope)
            self._load_rope()
        if rotation is not None:
            self.rotation = rotation.to(torch.bfloat16)
            self._load_rotation()

    def _weights(self):
        return (
            self.tt_hidden,
            self.tt_qr,
            self.tt_wk,
            self.tt_k_norm_weight,
            self.tt_k_norm_bias,
            self.tt_wq_b,
            self.tt_weights_proj,
            self.tt_cache,
        )

    def _kwargs(self):
        return dict(
            layer_idx=self.layer,
            num_layers=NUM_LAYERS,
            sp_axis=self.sp_axis,
            tp_axis=self.tp_axis,
            epsilon=self.epsilon,
            rope_tensors=self.tt_rope,
            rotation=self.tt_rotation,
            query_rotation=self.tt_query_rotation,
            key_limit=self.key_limit,
            num_links=self.num_links,
            compute_kernel_config=self.compute_kernel_config,
        )

    def positions(self, scalar=False):
        """(slot_idx, kv_actual_global, valid_global) of the loaded chunk: the position tensors, or as host ints."""
        if scalar:
            kv, valid = self.schedule[self.chunk]
            return (self.slot, kv, valid)
        return (self.tt_slot, self.tt_kv_actual, self.tt_valid)

    def call(self, op=None, *, scalar=False, positions=None, **overrides):
        """The op on the case's tensors; `overrides` replaces or adds keyword arguments (output_tensors, ...). scalar:
        pass the loaded chunk's positions as host ints instead of the position tensors; positions: pass these."""
        with oom_guard("op"):
            return (op or self.op)(
                *self._weights(),
                *(positions if positions is not None else self.positions(scalar)),
                **{**self._kwargs(), "ready_semaphore": self.ready_semaphore, **overrides},
            )

    def reference(self, chunk, *, projected_q=None):
        kv, valid = self.schedule[chunk]
        q, w, keys = pytorch_indexer_fused(
            self.hidden,
            self.qr,
            self.wk,
            self.k_norm_weight,
            self.k_norm_bias,
            self.wq_b,
            self.weights_proj,
            sp_axis=self.sp_axis,
            kv_actual=kv,
            epsilon=self.epsilon,
            rope=self.rope,
            rotation=self.rotation,
            query_rotation=self.query_rotation,
            projected_q=projected_q,
        )
        writes = cache_writes(keys, sp_axis=self.sp_axis, mesh_shape=self.mesh_shape, kv_actual=kv, valid_global=valid)
        return q, w, writes

    def read_cache(self):
        return device_torch(self.tt_cache, self.mesh_shape)

    def check(self, output, chunk, cache_before, *, projected_q=None):
        q, w, writes = self.reference(chunk, projected_q=projected_q)
        check_outputs(
            output,
            q,
            w,
            shapes=self.shapes,
            mesh_shape=self.mesh_shape,
            fp32_dest_acc_en=self.fp32_dest_acc_en,
            extras=self.extras,
            chunk=chunk,
        )
        check_cache(
            self.read_cache(),
            cache_before,
            writes,
            slot=self.slot,
            layer=self.layer,
            fp32_dest_acc_en=self.fp32_dest_acc_en,
            extras=self.extras,
            chunk=chunk,
        )


# --- Entry points ----------------------------------------------------------


def run_indexer_fused(inputs, *, mesh_device, extras=None, **axes):
    """Build one cell, run the whole chunk schedule, check every chunk's outputs and cache write. Raises
    CheckOutputError on a miss. Call as `run_indexer_fused(inputs, mesh_device=mesh_device, **axes)`."""
    case = IndexerCase(inputs, mesh_device=mesh_device, extras=extras, **_axis_kwargs(axes))
    for chunk in range(len(case.schedule)):
        case.load_chunk(chunk)
        before = case.read_cache()
        case.check(case.call(), chunk, before)


def _axis_kwargs(axes):
    keys = ("dtype", "weight_dtype", "layout", "variant", "fp32_dest_acc_en", "sp_axis", "num_links")
    return {k: axes[k] for k in keys}
