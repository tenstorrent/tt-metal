# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Multi-user chunked prefill for Kimi-K3: the oracle for packed (batched) forwards.

A packed forward holds several chunks, possibly from different users at different depths. Each layer runs its
attention once per chunk against that chunk's own user state -- an MLA layer its KV slab, a KDA layer its slot's
recurrent and convolution carries in the engine's slabs -- and its FFN (ffn_norm, MoE or dense FFN) once over
every chunk's rows. AttnRes needs nothing per chunk: every one of its reductions is over the hidden dimension, so
one walk covers all rows. Whatever the packing, each chunk's result must equal what that chunk gets alone. These
tests pin that down device against device, so they need the TTNN weight cache but no golden trace.

* test_k3_multiuser_interleaved_matches_sequential: one chunk per forward. N users prefilled chunk by chunk in
  round-robin order into one set of slots, and each user start to finish into another, must agree: last-layer
  output, every KDA layer's carries and every MLA layer's KV.
* test_k3_packed_forward_matches_one_chunk_forwards: two chunks per forward (FORWARD_CHUNKS). A schedule with
  partial chunks, a partial chunk followed by a real one, one user's consecutive chunks in the same forward (the
  second continues the first's KDA carry and reads its KV), users at different depths and empty tail chunks must
  match the same chunks each alone in its own forward, and those must match a model built for one chunk per
  forward.
* test_k3_packed_pad_rows_skip_the_moe: a partial chunk ahead of a full one, at a chunk-aligned and at a rotated
  (mid-slab) start. Every MoE layer's planner must count exactly the real rows' picks, and the
  real rows' output, KDA carries and KV must not depend on what the pad rows hold.
* test_k3_packed_traced_matches_eager: the same schedule through TtKimiK3Runtime.prefill_forward with use_trace
  (one capture per real-chunk count, each chunk position's slot and bounds read on device; a forward with an
  empty tail replays the capture for its real chunks) must leave the same KDA carries and KV as the eager packed
  forward.
* test_k3_packed_pipeline_matches_one_rank: the model split over two pipeline ranks on one mesh, packed forwards
  handed rank to rank, must match one rank: bit-exact with the plain residual stream, at PIPELINE_PCC under AttnRes;
  traced must match eager on both ranks.

Depth: 4 layers hold every Kimi-K3 layer kind: 0 KDA + dense FFN, 1-2 KDA + MoE, 3 MLA + MoE.

Meshes: galaxy 8x4 at 5,120-token chunks; the packed and traced tests also run on a 4x4 stage (Kimi-K3's serving
stage: SP on mesh axis 0) at 2,560, 640 rows per chip either way.

What packing may change: only rounding in AttnRes. With the plain residual stream (PlainResidualStream, the
bisection arm) a packed forward is bit-exact against one chunk per forward at every layer, KDA carry and KV slab,
MoE layers included (no #63555 effect here). TtAttnRes rounds a row differently depending on where the row sits in
the call: a chunk at position 1 of a forward differs from the same chunk at position 0 by ~1e-3 in ~1% of rows
after layer 0, which then compounds. So the packed test runs both: plain asserts bit-exact everywhere,
AttnRes asserts PCC bars.
"""

import copy
import gc
import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import is_blackhole
from models.demos.common.prefill.chunk_layout import pack_forward_tokens, rotated_chunk_positions
from models.demos.common.prefill.prefill_chunk import INVALID_SLOT, PrefillChunk, validate_chunks
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.kda.utils import read_slab_layer
from models.demos.deepseek_v3_d_p.tests.kimi_k3.golden import resolve_checkpoint
from models.demos.deepseek_v3_d_p.tests.kimi_k3.kda_slabs import attach_kda_states
from models.demos.deepseek_v3_d_p.tt.kda.state_adapter import KdaStates, deallocate_state
from models.demos.deepseek_v3_d_p.tt.kimi_k3.kda_geometry import kimi_k3_kda_geometry
from models.demos.deepseek_v3_d_p.tt.kimi_k3.residual import PlainResidualStream
from models.demos.deepseek_v3_d_p.tt.kimi_k3.runtime import TtKimiK3Runtime
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import cache_root
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import GateComputeMode, assert_gate_mode_matches_adapter
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params
from models.demos.deepseek_v3_d_p.tt.runners.kv_caches import KimiK3KvCaches
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntimeConfig
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import allocate_mla_kvpe_cache
from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural, unrotate_cache_layer
from tt_py_test_utils_common.utils_for_testing import comp_pcc

NUM_LAYERS = 4
SP_AXIS, TP_AXIS = 0, 1
# 640 rows per SP chip on the 8x4 mesh: the chunk the KDA recurrence and the TTNN cache are built for.
CHUNK = 5120
N_CHUNKS = 3
NUM_USERS = 3
# Two chunks per forward: 1,280 MoE rows per chip. Kimi-K3's shared-expert down projection runs out of L1 at 2,560.
FORWARD_CHUNKS = 2
GATE_MODE = GateComputeMode.DEVICE_FP32

# Interleaving changes only the order of whole forward() calls: bit-exact up to a reduction-order tie.
INTERLEAVED_PCC = 0.9999
# The AttnRes packed case (module docstring): bars with margin over the measured output PCC >= 0.99705 and KDA carry /
# KV PCC >= 0.99985 on galaxy 8x4, tight enough to catch a packing error. The plain-residual case is asserted bit-exact.
PACKED_STATE_PCC = 0.998
PACKED_OUTPUT_PCC = 0.995
# The packed model vs a model built for one chunk per forward (forward_chunks=1): the same chunk, but every matmul
# runs on FORWARD_CHUNKS chunks' rows in one and one chunk's in the other, so the two round differently from layer
# 0 on (measured on galaxy 8x4: output >= 0.9944 plain, >= 0.9957 AttnRes). A misplaced or mis-padded row would
# score far below.
SINGLE_MODEL_OUTPUT_PCC = 0.99
# Two different users must NOT agree; catches a comparison that reads the same slot twice.
DISTINCT_USERS_MAX_PCC = 0.99
# Traced and eager run the same programs (the traced ones read their scalars on device).
TRACED_PCC = 0.9999
K3_TRACE_REGION_SIZE = 256 * 1024 * 1024
# The model's L1_SMALL plus 512 B: the packed test builds a packed model and then a one-chunk model on one device, and
# at the model's 1,536 B the second build ran out of L1_SMALL for an all-gather's global semaphores (galaxy 8x4, main
# 0de8c7f3aad), though the first model was freed. The traced and pipeline tests fit at 1,536 B.
TEST_L1_SMALL_SIZE = KimiK3Config.L1_SMALL_SIZE + 512

MESH_PARAMS = [
    pytest.param(
        (8, 4),
        moe_block_device_params(
            KimiK3Config,
            torus_xy_device_params(l1_small_size=TEST_L1_SMALL_SIZE, trace_region_size=K3_TRACE_REGION_SIZE),
        ),
        2,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
        id="torus-xy-8x4",
    ),
]
# Kimi-K3's serving stage, one 4x4 tray half: SP=4 on axis 0, TP=4 on the axis-1 ring, at its 2,560-token chunk (640
# rows per chip, as 5,120 is on 8x4). Needs the Galaxy narrowed to one tray half (TT_VISIBLE_DEVICES and the 4x4
# descriptor); unnarrowed, requires_mesh_topology skips it.
MESH_PARAMS_4X4 = [
    pytest.param(
        (4, 4),
        moe_block_device_params(
            KimiK3Config,
            torus_x_device_params(l1_small_size=TEST_L1_SMALL_SIZE, trace_region_size=K3_TRACE_REGION_SIZE),
        ),
        1,
        marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
        id="torus-x-4x4",
    ),
]
CHUNK_TOKENS_PER_CHIP = 640


def _placement(mesh_device):
    """``(sp_axis, tp_axis, chunk)`` of this mesh: SP on axis 0, at 5,120 tokens on 8x4 and 2,560 on a 4x4 stage."""
    return SP_AXIS, TP_AXIS, CHUNK_TOKENS_PER_CHIP * tuple(mesh_device.shape)[SP_AXIS]


def _common(fn=None, *, meshes=MESH_PARAMS):
    marks = [
        pytest.mark.parametrize(
            "mesh_device, device_params, num_links", meshes, indirect=["mesh_device", "device_params"]
        ),
        pytest.mark.parametrize("variant", ["kimi_k3"], indirect=True, ids=["kimi_k3"]),
        pytest.mark.skipif(not is_blackhole(), reason="Kimi-K3 requires Blackhole"),
        pytest.mark.timeout(0),
    ]

    def apply(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn

    return apply(fn) if fn is not None else apply


def _cache_path(mesh_device, weight_cache_path, num_layers=NUM_LAYERS):
    sp, tp = tuple(mesh_device.shape)
    path = weight_cache_path / f"{sp}x{tp}"
    if (sp, tp) == (4, 4):  # the 4x4 stage's tensorbins, TP on axis 1, where its chunked-prefill tests keep them
        path = cache_root(Path(resolve_checkpoint()), (sp, tp), _placement(mesh_device)[1])
    assert TtKimiK3Transformer.check_cache_complete(
        path,
        num_layers,
        experts_per_chip=KimiK3Config.NUM_ROUTED_EXPERTS // (sp * tp),
        first_k_dense=KimiK3Config.NUM_DENSE_LAYERS,
    ), f"TTNN cache incomplete for {num_layers} layers at {path}"
    return path


def _log_l1(mesh_device, what: str) -> None:
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.L1)
    logger.info(
        f"[L1] {what}: {view.total_bytes_allocated_per_bank} B allocated a bank, largest free block "
        f"{view.largest_contiguous_bytes_free_per_bank} B"
    )


def _build(
    mesh_device, config, device_params, num_links, weight_cache_path, num_slots, forward_chunks=1, residual="attnres"
):
    """The 4-layer model from the TTNN cache, its KV cache and KDA slabs with ``num_slots`` user slots. ``residual``:
    "attnres" (the model) or "plain" (PlainResidualStream, the bisection arm)."""
    sp_axis, tp_axis, chunk = _placement(mesh_device)
    seq_cache = N_CHUNKS * chunk
    extra = {}
    if residual == "plain":
        extra["residual_factory"] = lambda hidden, block_residual=None: PlainResidualStream(hidden)
    model = TtKimiK3Transformer(
        mesh_device,
        config,
        KimiK3Config,
        {},
        num_layers=NUM_LAYERS,
        seq_len=chunk,
        max_seq_len=seq_cache,
        dispatch_buffer_capacity_factor=8,
        num_links=num_links,
        topology=per_axis_topology(device_params["fabric_config"]),
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        gate_fallback_mode=GATE_MODE,
        weight_cache_path=_cache_path(mesh_device, weight_cache_path),
        is_chunked=True,
        slot_num=num_slots,
        routing_use_l1_small_for_semaphores=True,
        tp_shard_kv=True,
        # No final norm: the comparisons read the residual stream's model-level AttnRes read.
        build_tail=False,
        forward_chunks=forward_chunks,
        **extra,
    )
    kvpe = allocate_mla_kvpe_cache(
        mesh_device=mesh_device,
        hf_config=config,
        max_seq_len=seq_cache,
        mesh_shape=tuple(mesh_device.shape),
        sp_axis=sp_axis,
        num_layers=model.schedule.num_mla_layers,
        num_users=num_slots,
        tp_axis=tp_axis,
        bank_aligned=False,  # paging alignment wants multiples of 8,192 tokens; this cache holds 3 chunks
    )
    attach_kda_states(mesh_device, model, sp_axis=sp_axis, tp_axis=tp_axis, num_slots=num_slots)
    return model, kvpe


def _token_ids(config, num_users, length):
    """Distinct deterministic in-vocab ids per user, [length] each."""
    return [
        torch.randint(0, config.vocab_size, (length,), generator=torch.Generator().manual_seed(1000 + u))
        for u in range(num_users)
    ]


def _forward_input(mesh_device, chunks, ids_by_slot, pad_ids=None):
    """A forward's tokens in the packed per-chip layout (pack_forward_tokens), SP-sharded on device. A partial
    chunk's tail and an empty chunk are padded with token 0, or with ``pad_ids`` (one id per pad row, in order)."""
    sp_axis, _, chunk = _placement(mesh_device)
    sp = mesh_device.shape[sp_axis]
    chunk_tokens = []
    pads = iter(pad_ids.tolist()) if pad_ids is not None else None
    for c in chunks:
        real = [] if c.is_empty else ids_by_slot[c.slot_id][c.actual_start : c.actual_end].tolist()
        pad = [0] * (chunk - len(real)) if pads is None else [next(pads) for _ in range(chunk - len(real))]
        chunk_tokens.append(real + pad)
    packed = pack_forward_tokens(chunk_tokens, [c.actual_start for c in chunks], sp)
    return ttnn.from_torch(
        torch.tensor(packed, dtype=torch.int64).reshape(sp, 1, len(chunks) * chunk // sp),
        device=mesh_device,
        dtype=ttnn.uint32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, None) if sp_axis == 0 else (None, 0)
        ),
    )


def _run_forward(model, kvpe, mesh_device, chunks, ids_by_slot, pad_ids=None):
    """One forward of ``chunks``; the residual stream's final read on host, [n * CHUNK, emb], in the packed
    per-chip row order. A one-chunk forward on a one-chunk model takes the regular (non-packed) path."""
    sp_axis, _, chunk = _placement(mesh_device)
    tokens = _forward_input(mesh_device, chunks, ids_by_slot, pad_ids)
    if len(chunks) == 1 and model.forward_chunks == 1:
        c = chunks[0]
        out = model.forward(
            tokens,
            kvpe,
            actual_isl=chunk,
            actual_start=c.actual_start,
            actual_end=c.actual_end,
            cache_user_id=c.slot_id,
        )
    else:
        out = model.forward(tokens, kvpe, actual_isl=chunk, chunks=chunks)
    ttnn.synchronize_device(mesh_device)
    ttnn.deallocate(tokens)
    # Rows (dim 2) concatenate over SP, columns (dim 3) over TP.
    host = ttnn.to_torch(
        out,
        mesh_composer=ttnn.ConcatMesh2dToTensor(
            mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(2, 3) if sp_axis == 0 else (3, 2)
        ),
    ).to(torch.float32)
    ttnn.deallocate(out)
    return host[0, 0]


def _chunk_real_rows(hidden, k, num_chunks, chunk_obj, sp, chunk=CHUNK):
    """Chunk k's real rows out of a forward's host output (chip-major: chip c holds every chunk's rows back to
    back), as [n_real, emb]."""
    chunk_local = chunk // sp
    positions = rotated_chunk_positions(chunk_obj.actual_start, sp, chunk_local)
    rows = []
    for c in range(sp):
        base = (c * num_chunks + k) * chunk_local
        for r in range(chunk_local):
            if positions[c][r] < chunk_obj.actual_end:
                rows.append(hidden[base + r])
    return torch.stack(rows)


def _shards(tensor):
    return torch.cat([ttnn.to_torch(t).flatten().to(torch.float32) for t in ttnn.get_device_tensors(tensor)])


def _kda_slot(mesh_device, slabs, slot, layer_idx):
    """Layer ``layer_idx``'s carries at ``slot``, every device's shard flattened: (recurrent, convolution)."""
    state = read_slab_layer(mesh_device, slabs, slot, layer_idx)
    try:
        return _shards(state.recurrent), _shards(state.convolution)
    finally:
        deallocate_state(state)


def _kv_slots(kvpe, mesh_device, num_mla_layers, num_slots=None):
    """Per-slot KV rows. ``num_slots`` defaults to what the cache holds: a traced packed runtime's cache has one more
    slot than the KDA slabs, the scratch slot an empty chunk position writes."""
    rows, _ = gather_cache_natural(kvpe.storage, mesh_device, tp_shard_kv=True, sp_axis=_placement(mesh_device)[0])
    if num_slots is None:
        num_slots = rows.shape[0] // num_mla_layers
    assert rows.shape[0] == num_slots * num_mla_layers, (rows.shape, num_slots, num_mla_layers)
    return [rows[s * num_mla_layers : (s + 1) * num_mla_layers] for s in range(num_slots)]


def _real_kv_rows(kvpe, mesh_device, num_mla_layers, chunk, lengths):
    """Per slot, per MLA layer, the KV rows of positions [0, lengths[slot]) in natural order: what a later chunk
    reads."""
    rows, stripes = gather_cache_natural(
        kvpe.storage, mesh_device, tp_shard_kv=True, sp_axis=_placement(mesh_device)[0]
    )
    positions = blockcyclic_positions(stripes, chunk, rows.shape[1])
    return [
        [unrotate_cache_layer(rows[s * num_mla_layers + l], positions, n) for l in range(num_mla_layers)]
        for s, n in enumerate(lengths)
    ]


def _pcc(a, b):
    _, pcc = comp_pcc(a, b)
    return float(pcc)


def _compare_state(label, mesh_device, model, kvpe, pairs, *, exact_layers, threshold):
    """Every (reference slot, slot under test) pair: each KDA layer's two carries and each MLA layer's KV. Layers in
    ``exact_layers`` must be bit-exact, the rest at least ``threshold`` PCC. Returns the failures."""
    failures = []
    slabs = model.kda_states
    kv = _kv_slots(kvpe, mesh_device, model.schedule.num_mla_layers)

    def check(name, layer, ref, got, ref_slot, got_slot):
        if layer in exact_layers:
            diff = (ref - got).abs().max().item()
            logger.info(f"[{label}] slot {got_slot} vs {ref_slot} {name}[{layer}] max|diff| {diff:.3e}")
            if diff != 0:
                failures.append(f"slot {got_slot} {name} layer {layer} not bit-exact (max|diff| {diff:.3e})")
        else:
            pcc = _pcc(ref, got)
            logger.info(f"[{label}] slot {got_slot} vs {ref_slot} {name}[{layer}] PCC {pcc:.6f}")
            if pcc < threshold:
                failures.append(f"slot {got_slot} {name} layer {layer} PCC {pcc:.6f} < {threshold}")

    for ref_slot, got_slot in pairs:
        for layer in model.schedule.rank_kda_layer_ids():
            ref = _kda_slot(mesh_device, slabs, ref_slot, layer)
            got = _kda_slot(mesh_device, slabs, got_slot, layer)
            check("kda_recurrent", layer, ref[0], got[0], ref_slot, got_slot)
            check("kda_convolution", layer, ref[1], got[1], ref_slot, got_slot)
        # The schedule lists the whole model's MLA layers; this rank holds the first num_mla_layers of them.
        for rank, layer in enumerate(model.schedule.mla_layer_ids[: model.schedule.num_mla_layers]):
            check("kvpe", layer, kv[ref_slot][rank], kv[got_slot][rank], ref_slot, got_slot)
    return failures


def _packed_schedule(chunk=CHUNK):
    """(user lengths, forwards) for four users. Every forward holds FORWARD_CHUNKS (2) chunks; user u lives in slot
    u. Covers an empty tail chunk, one user's consecutive chunks in the same forward (the second continues the first's
    KDA carry and reads its KV), a partial chunk followed by a real one at a different depth, and a partial chunk
    alone. Starts are 32-aligned (KDA); ends are not."""
    C = chunk
    lengths = [3 * C, C + 704, 896, 2 * C]  # A: 3 full, B: full + partial, C: one partial, D: 2 full
    E = PrefillChunk(0, 0, 0)
    forwards = [
        [PrefillChunk(0, 0, C), PrefillChunk(1, 0, C)],
        [PrefillChunk(0, C, 2 * C), E],
        [PrefillChunk(3, 0, C), PrefillChunk(3, C, 2 * C)],
        [PrefillChunk(2, 0, 896), PrefillChunk(0, 2 * C, 3 * C)],
        [PrefillChunk(1, C, C + 704), E],
    ]
    return lengths, forwards


def _config(config_only, chunk=CHUNK):
    config = copy.deepcopy(config_only)  # config_only is shared process-wide
    config.max_seq_len = N_CHUNKS * chunk
    return config


@_common
def test_k3_multiuser_interleaved_matches_sequential(
    variant, config_only, mesh_device, device_params, num_links, weight_cache_path
):
    """Round-robin over users (slots N..2N-1) must reproduce each user run alone (slots 0..N-1)."""
    assert_gate_mode_matches_adapter(variant, GATE_MODE)
    num_slots = 2 * NUM_USERS
    mesh_device.enable_program_cache()
    config = _config(config_only)
    model, kvpe = _build(mesh_device, config, device_params, num_links, weight_cache_path, num_slots)
    try:
        ids = _token_ids(config, NUM_USERS, N_CHUNKS * CHUNK)
        ids_by_slot = {s: ids[s % NUM_USERS] for s in range(num_slots)}

        def run(slot, c):
            return _run_forward(model, kvpe, mesh_device, [PrefillChunk(slot, c * CHUNK, (c + 1) * CHUNK)], ids_by_slot)

        sequential = {(u, c): run(u, c) for u in range(NUM_USERS) for c in range(N_CHUNKS)}
        interleaved = {}
        for c in range(N_CHUNKS):
            for u in range(NUM_USERS):
                interleaved[(u, c)] = run(NUM_USERS + u, c)

        failures = []
        for key, ref in sequential.items():
            pcc = _pcc(ref, interleaved[key])
            logger.info(f"[interleaved] user {key[0]} chunk {key[1]} output PCC {pcc:.6f}")
            if pcc < INTERLEAVED_PCC:
                failures.append(f"user {key[0]} chunk {key[1]} output PCC {pcc:.6f} < {INTERLEAVED_PCC}")
        failures += _compare_state(
            "interleaved",
            mesh_device,
            model,
            kvpe,
            [(u, NUM_USERS + u) for u in range(NUM_USERS)],
            exact_layers=(),
            threshold=INTERLEAVED_PCC,
        )
        cross = _pcc(sequential[(0, N_CHUNKS - 1)], sequential[(1, N_CHUNKS - 1)])
        assert cross < DISTINCT_USERS_MAX_PCC, f"users 0 and 1 produced the same output (PCC {cross:.6f})"
        assert not failures, f"[interleaved] {len(failures)} mismatch(es):\n" + "\n".join(failures)
    finally:
        model.release_sub_device_managers()


@pytest.mark.parametrize("residual", ["attnres", "plain"])
@_common(meshes=MESH_PARAMS + MESH_PARAMS_4X4)
def test_k3_packed_forward_matches_one_chunk_forwards(
    variant, config_only, mesh_device, device_params, num_links, weight_cache_path, residual
):
    """Packed forwards (slots 0..3) must reproduce every chunk run alone in its own forward (slots 4..7).

    Both sides use the same packed model; the reference forward is the chunk followed by empty chunks, so the
    comparison isolates what sharing a forward with other chunks does to a chunk. Plain residual: bit-exact
    everywhere. AttnRes: PCC bars, since it rounds a row by its position in the call (module docstring).
    A second model built for one chunk per forward (forward_chunks=1, the regular path) then runs the same
    chunks, and the packed model's one-chunk forwards must match its outputs: that catches an error common to
    every packed forward (row layout, the MoE sized for FORWARD_CHUNKS chunks, padding).
    """
    exact = residual == "plain"
    assert_gate_mode_matches_adapter(variant, GATE_MODE)
    sp_axis, _, chunk = _placement(mesh_device)
    sp = mesh_device.shape[sp_axis]
    lengths, forwards = _packed_schedule(chunk)
    num_users = len(lengths)
    num_slots = 2 * num_users
    mesh_device.enable_program_cache()
    config = _config(config_only, chunk)
    _log_l1(mesh_device, "before the packed model")
    model, kvpe = _build(
        mesh_device,
        config,
        device_params,
        num_links,
        weight_cache_path,
        num_slots,
        forward_chunks=FORWARD_CHUNKS,
        residual=residual,
    )
    try:
        for chunks in forwards:
            validate_chunks(
                chunks,
                chunk_size=chunk,
                forward_chunks=FORWARD_CHUNKS,
                num_users=num_slots,
                max_seq_len=N_CHUNKS * chunk,
            )
        ids = _token_ids(config, num_users, max(lengths))
        ids_by_slot = {s: ids[s % num_users] for s in range(num_slots)}
        empty = PrefillChunk(0, 0, 0)

        packed = {}
        for f, chunks in enumerate(forwards):
            logger.info(f"[packed] forward {f}: {chunks}")
            hidden = _run_forward(model, kvpe, mesh_device, chunks, ids_by_slot)
            for k, c in enumerate(chunks):
                if not c.is_empty:
                    packed[(c.slot_id, c.actual_start)] = _chunk_real_rows(hidden, k, FORWARD_CHUNKS, c, sp, chunk)

        failures = []
        alone = {}  # (slot, actual_start) -> real rows of the chunk alone in a packed forward
        for chunks in forwards:
            for c in chunks:
                if c.is_empty:
                    continue
                ref_chunk = PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end)
                hidden = _run_forward(
                    model, kvpe, mesh_device, [ref_chunk] + [empty] * (FORWARD_CHUNKS - 1), ids_by_slot
                )
                ref = _chunk_real_rows(hidden, 0, FORWARD_CHUNKS, ref_chunk, sp, chunk)
                alone[(c.slot_id, c.actual_start)] = ref
                got = packed[(c.slot_id, c.actual_start)]
                pcc = _pcc(ref, got)
                diff = (ref - got).abs().max().item()
                logger.info(f"[packed] {residual} {c} output PCC {pcc:.6f} max|diff| {diff:.3e}")
                if exact and diff != 0:
                    failures.append(f"{c} output not bit-exact (max|diff| {diff:.3e})")
                elif pcc < PACKED_OUTPUT_PCC:
                    failures.append(f"{c} output PCC {pcc:.6f} < {PACKED_OUTPUT_PCC}")

        failures += _compare_state(
            f"packed-{residual}",
            mesh_device,
            model,
            kvpe,
            [(u + num_users, u) for u in range(num_users)],
            exact_layers=tuple(range(NUM_LAYERS)) if exact else (),
            threshold=PACKED_STATE_PCC,
        )
        cross = _pcc(packed[(0, 0)], packed[(3, 0)])
        assert cross < DISTINCT_USERS_MAX_PCC, f"users A and D produced the same output (PCC {cross:.6f})"
    finally:
        model.release_sub_device_managers()
    del model, kvpe
    gc.collect()  # free the packed model's device buffers (its MoE block's with them) before the second model allocates
    _log_l1(mesh_device, "packed model freed")
    # The program cache keeps the packed model's programs, and with them the global semaphores their ops took (AttnRes's
    # among them), in the top of L1, where the second model's ring-MLA programs need their static CBs. A second model on
    # the mesh compiles its own programs: start it on an empty cache.
    mesh_device.disable_and_clear_program_cache()
    mesh_device.enable_program_cache()
    _log_l1(mesh_device, "program cache cleared")

    single, single_kvpe = _build(
        mesh_device, config, device_params, num_links, weight_cache_path, num_users, forward_chunks=1, residual=residual
    )
    try:
        for chunks in forwards:
            for c in chunks:
                if c.is_empty:
                    continue
                hidden = _run_forward(single, single_kvpe, mesh_device, [c], ids_by_slot)
                ref = _chunk_real_rows(hidden, 0, 1, c, sp, chunk)
                got = alone[(c.slot_id, c.actual_start)]
                pcc = _pcc(ref, got)
                diff = (ref - got).abs().max().item()
                logger.info(f"[single] {residual} {c} output PCC {pcc:.6f} max|diff| {diff:.3e}")
                if pcc < SINGLE_MODEL_OUTPUT_PCC:
                    failures.append(f"{c} output PCC {pcc:.6f} vs forward_chunks=1 < {SINGLE_MODEL_OUTPUT_PCC}")
        assert not failures, f"[packed] {len(failures)} mismatch(es):\n" + "\n".join(failures)
    finally:
        single.release_sub_device_managers()


def _capture_packed_counts(monkeypatch):
    """Wrap the MoE block FFN to read, after every eager packed MoE call, how many (row, expert) picks its planner
    counted: each chip's slice of the head's per-expert counts (its own experts), summed over the mesh. A list, one
    total per MoE call."""
    calls = []
    call = TtMoEBlockFfn.__call__

    def capture(self, x, *args, chunks=None, forward_chunks=None, **kwargs):
        assert chunks is not None, "this hook reads eager packed forwards only"
        y = call(self, x, *args, chunks=chunks, forward_chunks=forward_chunks, **kwargs)
        R = tuple(self.mesh.shape)[self.options.sp_axis]
        block = self._block(int(x.shape[-2]) * R, forward_chunks if forward_chunks is not None else len(chunks))
        epc = KimiK3Config.NUM_ROUTED_EXPERTS // self.mesh.get_num_devices()
        total = 0
        for i, d in enumerate(ttnn.get_device_tensors(block.last_head.counts)):
            total += int(ttnn.to_torch(d).reshape(-1)[i * epc : (i + 1) * epc].to(torch.int64).sum())
        calls.append(total)
        return y

    monkeypatch.setattr(TtMoEBlockFfn, "__call__", capture)
    return calls


@_common(meshes=MESH_PARAMS + MESH_PARAMS_4X4)
def test_k3_packed_pad_rows_skip_the_moe(
    variant, config_only, mesh_device, device_params, num_links, weight_cache_path, monkeypatch
):
    """A partial chunk ahead of a full one in a packed forward: its pad rows sit between two chunks' real rows on every
    chip, so only the forward's chunk bounds (MoEBlockPacking) keep them out of the experts.

    Forward 0 puts user A's first chunk (896 tokens) ahead of user B's full one; forward 1 puts A's second turn, which
    starts mid-slab at 896 (a rotated chunk: each chip's real rows are a prefix of its block, but which rows those are
    depends on the start), ahead of B's second chunk. Every MoE layer's planner must count exactly the real rows'
    picks (real rows x NUM_EXPERTS_PER_TOKEN): a routed pad row or a dropped real row changes the total. Then the same forwards run in fresh slots with random
    tokens in the pad rows, and every real row's output, KDA carry and KV must be bit-exact (plain residual stream,
    which a packed forward keeps bit-exact): nothing a pad row holds may reach a real row."""
    assert_gate_mode_matches_adapter(variant, GATE_MODE)
    sp_axis, _, chunk = _placement(mesh_device)
    sp = mesh_device.shape[sp_axis]
    first, second = 896, 1600  # A's two turns; second starts at 896, mid-slab
    forwards = [
        [PrefillChunk(0, 0, first), PrefillChunk(1, 0, chunk)],
        [PrefillChunk(0, first, first + second), PrefillChunk(1, chunk, 2 * chunk)],
    ]
    num_users, num_slots = 2, 4
    mesh_device.enable_program_cache()
    config = _config(config_only, chunk)
    model, kvpe = _build(
        mesh_device,
        config,
        device_params,
        num_links,
        weight_cache_path,
        num_slots,
        forward_chunks=FORWARD_CHUNKS,
        residual="plain",
    )
    calls = _capture_packed_counts(monkeypatch)
    try:
        for chunks in forwards:
            validate_chunks(
                chunks,
                chunk_size=chunk,
                forward_chunks=FORWARD_CHUNKS,
                num_users=num_slots,
                max_seq_len=N_CHUNKS * chunk,
            )
        ids = _token_ids(config, num_users, 2 * chunk)
        ids_by_slot = {s: ids[s % num_users] for s in range(num_slots)}
        k = KimiK3Config.NUM_EXPERTS_PER_TOKEN

        failures = []
        outputs = []
        for f, chunks in enumerate(forwards):
            calls.clear()
            hidden = _run_forward(model, kvpe, mesh_device, chunks, ids_by_slot)
            outputs.append([_chunk_real_rows(hidden, j, FORWARD_CHUNKS, c, sp, chunk) for j, c in enumerate(chunks)])
            real = sum(c.actual_end - c.actual_start for c in chunks)
            assert calls, "no MoE layer ran"
            for layer, total in enumerate(calls):
                logger.info(
                    f"[pad rows] forward {f} MoE call {layer}: planner counted {total} picks, "
                    f"{real} real rows x {k} = {real * k}"
                )
                if total != real * k:
                    failures.append(f"forward {f} MoE call {layer}: {total} picks counted, want {real * k}")
        assert not failures, f"[pad rows] {len(failures)} routing error(s):\n" + "\n".join(failures)
        monkeypatch.undo()

        # The same forwards in slots 2, 3 with random pad tokens: the real rows must not move.
        gen = torch.Generator().manual_seed(7)
        for f, chunks in enumerate(forwards):
            moved = [PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end) for c in chunks]
            pad_ids = torch.randint(1, config.vocab_size, (FORWARD_CHUNKS * chunk,), generator=gen)
            hidden = _run_forward(model, kvpe, mesh_device, moved, ids_by_slot, pad_ids)
            for k, c in enumerate(moved):
                got = _chunk_real_rows(hidden, k, FORWARD_CHUNKS, c, sp, chunk)
                diff = (outputs[f][k] - got).abs().max().item()
                logger.info(f"[pad rows] forward {f} {c} output vs zero pads max|diff| {diff:.3e}")
                if diff != 0:
                    failures.append(f"forward {f} {c}: output moved with the pad tokens (max|diff| {diff:.3e})")
        # KDA carries (the state at each slot's last real token) and the KV of every real position: bit-exact. An
        # eager forward leaves its pad rows' KV past actual_end, which nothing reads, so that is not compared.
        lengths = [first + second, 2 * chunk] * 2  # per slot: slots 2, 3 mirror 0, 1
        kv = _real_kv_rows(kvpe, mesh_device, model.schedule.num_mla_layers, chunk, lengths)
        for u in range(num_users):
            ref_slot, got_slot = u, u + num_users
            for layer in model.schedule.rank_kda_layer_ids():
                ref = _kda_slot(mesh_device, model.kda_states, ref_slot, layer)
                got = _kda_slot(mesh_device, model.kda_states, got_slot, layer)
                for name, a, b in (("kda_recurrent", ref[0], got[0]), ("kda_convolution", ref[1], got[1])):
                    diff = (a - b).abs().max().item()
                    logger.info(f"[pad rows] slot {got_slot} {name}[{layer}] max|diff| {diff:.3e}")
                    if diff != 0:
                        failures.append(f"slot {got_slot} {name} layer {layer} moved with the pads ({diff:.3e})")
            for rank, layer in enumerate(model.schedule.mla_layer_ids[: model.schedule.num_mla_layers]):
                diff = (kv[ref_slot][rank] - kv[got_slot][rank]).abs().max().item()
                logger.info(f"[pad rows] slot {got_slot} kvpe[{layer}] max|diff| {diff:.3e}")
                if diff != 0:
                    failures.append(f"slot {got_slot} kvpe layer {layer} moved with the pads ({diff:.3e})")
        assert not failures, f"[pad rows] {len(failures)} mismatch(es):\n" + "\n".join(failures)
    finally:
        model.release_sub_device_managers()


@_common(meshes=MESH_PARAMS + MESH_PARAMS_4X4)
def test_k3_packed_traced_matches_eager(
    variant, config_only, mesh_device, device_params, num_links, weight_cache_path, monkeypatch
):
    """Traced packed forwards (slots 0..3) must leave the same KDA carries and KV as the eager packed forward of the
    same chunks on the same model (slots 4..7)."""
    assert_gate_mode_matches_adapter(variant, GATE_MODE)
    sp_axis, tp_axis, chunk = _placement(mesh_device)
    lengths, forwards = _packed_schedule(chunk)
    num_users = len(lengths)
    num_slots = 2 * num_users
    seq_cache = N_CHUNKS * chunk
    config = _config(config_only, chunk)
    rt_config = TtPrefillRuntimeConfig(
        num_layers=NUM_LAYERS,
        max_seq_len=seq_cache,
        mesh_shape=tuple(mesh_device.shape),
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        chunk_size=chunk,
        forward_tokens_budget=FORWARD_CHUNKS * chunk,
        num_users=num_slots,
        num_links=num_links,
        topology=per_axis_topology(device_params["fabric_config"]),
        capacity_factor=8,
        gate_fallback_mode=GATE_MODE,
        model_cfg=KimiK3Config,
        routing_use_l1_small_for_semaphores=True,
        weight_cache_path=_cache_path(mesh_device, weight_cache_path),
        # Layer 3 is MLA, so the last layer may be KV-only: the caches are the output.
        kv_only_last_layer=True,
        use_trace=True,
        tp_shard_kv=True,
        # Kimi-K3's MLA cache is dense (the K3 adapter resolves this to None); the config default is GLM's.
        sparse_kv_cache_format=None,
    )
    mesh_device.enable_program_cache()
    runtime = TtKimiK3Runtime(mesh_device, config, {}, rt_config)
    model = runtime.model
    caches = KimiK3KvCaches(
        kvpe=allocate_mla_kvpe_cache(
            mesh_device=mesh_device,
            hf_config=config,
            max_seq_len=seq_cache,
            mesh_shape=tuple(mesh_device.shape),
            sp_axis=sp_axis,
            num_layers=model.schedule.num_mla_layers,
            # The users plus the traced forward's scratch slot for an empty chunk position.
            num_users=rt_config.cache_num_users,
            tp_axis=tp_axis,
            bank_aligned=False,  # paging alignment wants multiples of 8,192 tokens; this cache holds 3 chunks
        ),
        # num_users exactly: the scratch slot is out of range for the KDA copies, which skip it on device.
        kda_states=KdaStates.allocate(
            mesh_device,
            kimi_k3_kda_geometry(tuple(mesh_device.shape), sp_axis, tp_axis),
            layer_ids=model.schedule.rank_kda_layer_ids(),
            num_slots=num_slots,
        ),
    )
    # Check only this model's calls. A reused mesh can also hold single-chunk RMSNorm resources.
    ccl = model.layers[0].attn_norm.tt_ccl
    get_resources = ccl.get_fused_rmsnorm_resources
    resources_by_rows = {}

    def track_resources(x, *args, **kwargs):
        pair = get_resources(x, *args, **kwargs)
        resources_by_rows.setdefault(x.shape[2], set()).add(id(pair))
        return pair

    monkeypatch.setattr(ccl, "get_fused_rmsnorm_resources", track_resources)
    try:
        runtime.compile(caches)
        runtime.capture_trace(caches)
        assert runtime.capture_new_programs == {1: 0, 2: 0}
        partial = resources_by_rows[CHUNK_TOKENS_PER_CHIP]
        assert len(partial) == 2 and partial == resources_by_rows[2 * CHUNK_TOKENS_PER_CHIP]
        ids = _token_ids(config, num_users, max(lengths))

        def forward_input(chunks, user_of):
            tokens = []
            for c in chunks:
                real = [] if c.is_empty else ids[user_of(c.slot_id)][c.actual_start : c.actual_end].tolist()
                tokens.append(real + [0] * (chunk - len(real)))
            return runtime.make_forward_input(tokens, [c.actual_start for c in chunks])

        for f, chunks in enumerate(forwards):
            logger.info(f"[traced] forward {f}: {chunks}")
            runtime.prefill_forward(forward_input(chunks, lambda s: s), caches, chunks)
        ttnn.synchronize_device(mesh_device)

        # Eager reference on the same model: an untraced packed forward runs the host-scalar programs.
        for chunks in forwards:
            ref = [
                c if c.is_empty else PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end) for c in chunks
            ]
            inp = forward_input(ref, lambda s: s - num_users)
            model.forward(inp, caches.kvpe, actual_isl=chunk, chunks=ref)
            ttnn.deallocate(inp)
        ttnn.synchronize_device(mesh_device)

        failures = _compare_state(
            "traced",
            mesh_device,
            model,
            caches.kvpe,
            [(u + num_users, u) for u in range(num_users)],
            exact_layers=(),
            threshold=TRACED_PCC,
        )
        kv = _kv_slots(caches.kvpe, mesh_device, model.schedule.num_mla_layers, rt_config.cache_num_users)
        cross = _pcc(kv[0][-1], kv[3][-1])
        assert cross < DISTINCT_USERS_MAX_PCC, f"users A and D hold the same KV (PCC {cross:.6f})"
        assert not failures, f"[traced] {len(failures)} mismatch(es):\n" + "\n".join(failures)
    finally:
        runtime.release_trace()


PERF_REPLAYS = int(os.environ.get("K3_PACKED_PERF_REPLAYS", "5"))


def _metadata_msg(mesh_device, words):
    """A one-chunk forward's socket record, ``(slot, start, end)`` uint32 words replicated to every chip."""
    return ttnn.from_torch(
        torch.tensor(list(words), dtype=torch.int64).reshape(1, 1, 1, len(words)),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@pytest.mark.skipif(
    os.environ.get("CI") == "true" or "TT_GH_CI_INFRA" in os.environ, reason="local measurement, no pass/fail bar"
)
@pytest.mark.parametrize("forward_chunks", [1, 2], ids=["f1", "f2"])
@_common
def test_k3_packed_forward_perf(
    variant, config_only, mesh_device, device_params, num_links, weight_cache_path, forward_chunks
):
    """Traced time per forward and real tokens/s at one chunk per forward (prefill_chunk) and two (prefill_forward) on
    the 4-layer model (every layer kind), each chunk a full 5,120 tokens from its own user at depth 0. Record only:
    attention runs once per chunk either way, so the difference is the one MoE call."""
    assert_gate_mode_matches_adapter(variant, GATE_MODE)
    config = _config(config_only)
    seq_cache = CHUNK
    rt_config = TtPrefillRuntimeConfig(
        num_layers=NUM_LAYERS,
        max_seq_len=seq_cache,
        mesh_shape=tuple(mesh_device.shape),
        chunk_size=CHUNK,
        forward_tokens_budget=forward_chunks * CHUNK,
        num_users=forward_chunks,
        num_links=num_links,
        topology=per_axis_topology(device_params["fabric_config"]),
        capacity_factor=8,
        gate_fallback_mode=GATE_MODE,
        model_cfg=KimiK3Config,
        routing_use_l1_small_for_semaphores=True,
        weight_cache_path=_cache_path(mesh_device, weight_cache_path),
        kv_only_last_layer=True,
        use_trace=True,
        tp_shard_kv=True,
        sparse_kv_cache_format=None,
    )
    mesh_device.enable_program_cache()
    runtime = TtKimiK3Runtime(mesh_device, config, {}, rt_config)
    model = runtime.model
    caches = KimiK3KvCaches(
        kvpe=allocate_mla_kvpe_cache(
            mesh_device=mesh_device,
            hf_config=config,
            max_seq_len=seq_cache,
            mesh_shape=tuple(mesh_device.shape),
            sp_axis=SP_AXIS,
            num_layers=model.schedule.num_mla_layers,
            num_users=rt_config.cache_num_users,
            tp_axis=TP_AXIS,
            bank_aligned=False,
        ),
        kda_states=KdaStates.allocate(
            mesh_device,
            kimi_k3_kda_geometry(tuple(mesh_device.shape), SP_AXIS, TP_AXIS),
            layer_ids=model.schedule.rank_kda_layer_ids(),
            num_slots=forward_chunks,
        ),
    )
    try:
        runtime.compile(caches)
        runtime.capture_trace(caches)
        ids = _token_ids(config, forward_chunks, CHUNK)
        chunks = [PrefillChunk(slot, 0, CHUNK) for slot in range(forward_chunks)]
        tokens = [ids[slot][:CHUNK].tolist() for slot in range(forward_chunks)]
        times = []
        for _ in range(1 + PERF_REPLAYS):
            # One chunk per forward is the regular path (prefill_chunk), what packing is measured against.
            packed = forward_chunks > 1
            inp = (
                runtime.make_forward_input(tokens, [0] * forward_chunks)
                if packed
                else runtime.make_chunk_input(tokens[0])
            )
            # A traced one-chunk forward reads its (slot, start, end) from the socket record on device.
            msg = None if packed else _metadata_msg(mesh_device, (0, 0, CHUNK))
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            if packed:
                runtime.prefill_forward(inp, caches, chunks)
            else:
                runtime.prefill_chunk(inp, caches, slot_id=0, actual_start=0, actual_end=CHUNK, metadata_msg=msg)
            ttnn.synchronize_device(mesh_device)
            times.append(time.perf_counter() - t0)
            if msg is not None:
                ttnn.deallocate(msg)
        median_ms = statistics.median(times[1:]) * 1e3
        logger.info(
            f"K3_PACKED_PERF forward_chunks={forward_chunks} layers={NUM_LAYERS} median_ms={median_ms:.2f} "
            f"real_tok_per_s={forward_chunks * CHUNK / median_ms * 1e3:.0f} replays={PERF_REPLAYS}"
        )
    finally:
        runtime.release_trace()


# A pipeline split must land on an AttnRes block edge (a multiple of 12), so the smallest is rank 0 = layers 0..11 and
# rank 1 = layers 12..15: every K3 layer kind on both sides of the boundary, the last layer MLA (KV-only), and a sealed
# AttnRes snapshot crossing it.
PIPELINE_LAYERS = 16
PIPELINE_SPLIT = 12
D2H_READ_TIMEOUT_S = 120
# Why two ranks round differently from one under AttnRes, although the planes cross in the same dtype and layout: the
# call shape at the boundary. In one rank, layer 11's output is still a pending write when layer 12's read runs, and
# attn_res_gather_softmax(pending=...) scores the stream with that addend folded in inside the kernel. At a split,
# rank 0's handoff settles it first with a separate ttnn.add (TtAttnResStream.detach), so rank 1's first read scores an
# already-materialized sum. Everything after it follows. Rank 0 stays bit-exact; rank 1 measured PCC >= 0.999743 on
# galaxy 8x4. This is a serving property of any Kimi-K3 split, packed or not -- its own one-chunk split test
# (test_transformer_pipeline_split.py) gates on PCC too -- and handing the pending addend over as its own plane would
# remove it. With the plain residual stream there is no deferred write, and the split is asserted bit-exact.
PIPELINE_PCC = 0.9995


class _PlainK3Transformer(TtKimiK3Transformer):
    """Kimi-K3 on the plain residual stream (the bisection arm), as a runtime builds it: the handoff is the live sum
    alone, with no sealed AttnRes snapshots."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, residual_factory=lambda hidden, block_residual=None: PlainResidualStream(hidden), **kwargs
        )

    @property
    def inbound_planes(self) -> int:
        return 1

    @property
    def outbound_planes(self) -> int:
        return 1


class _PlainK3Runtime(TtKimiK3Runtime):
    MODEL_CLS = _PlainK3Transformer

    @property
    def activation_planes(self) -> int:
        """The live sum alone, matching _PlainK3Transformer's handoff."""
        return 1


def _read_d2h_records(service, count):
    """``count`` 12 B (slot, start, end) records off the D2H FIFO, failing (not hanging) if fewer arrive."""
    import struct
    import threading

    records, errors = [], []

    def read():
        try:
            for _ in range(count):
                records.append(struct.unpack("<3I", service.read_metadata()[:12]))
        except Exception as e:  # surfaced below
            errors.append(e)

    t = threading.Thread(target=read, daemon=True)
    t.start()
    t.join(D2H_READ_TIMEOUT_S)
    assert not errors, errors
    assert not t.is_alive(), f"only {len(records)} of {count} D2H ack records arrived in {D2H_READ_TIMEOUT_S}s"
    return records


def _pipeline_rt_config(mesh_device, device_params, num_links, cache_path, first, n, num_slots, use_trace):
    return TtPrefillRuntimeConfig(
        num_layers=n,
        max_seq_len=N_CHUNKS * CHUNK,
        mesh_shape=tuple(mesh_device.shape),
        chunk_size=CHUNK,
        forward_tokens_budget=FORWARD_CHUNKS * CHUNK,
        num_users=num_slots,
        num_links=num_links,
        topology=per_axis_topology(device_params["fabric_config"]),
        capacity_factor=8,
        gate_fallback_mode=GATE_MODE,
        model_cfg=KimiK3Config,
        routing_use_l1_small_for_semaphores=True,
        weight_cache_path=cache_path,
        kv_only_last_layer=first + n == PIPELINE_LAYERS,
        use_trace=use_trace,
        tp_shard_kv=True,
        sparse_kv_cache_format=None,
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=first + n == PIPELINE_LAYERS,
    )


def _pipeline_caches(mesh_device, config, runtime):
    """A rank's caches: its MLA layers' KV at cache_num_users slots (the traced scratch slot included), its KDA
    layers' slabs at num_users."""
    model = runtime.model
    return KimiK3KvCaches(
        kvpe=allocate_mla_kvpe_cache(
            mesh_device=mesh_device,
            hf_config=config,
            max_seq_len=N_CHUNKS * CHUNK,
            mesh_shape=tuple(mesh_device.shape),
            sp_axis=SP_AXIS,
            num_layers=model.schedule.num_mla_layers,
            num_users=runtime.config.cache_num_users,
            tp_axis=TP_AXIS,
            bank_aligned=False,  # 15,360 tokens is not a multiple of 8,192
        ),
        kda_states=KdaStates.allocate(
            mesh_device,
            kimi_k3_kda_geometry(tuple(mesh_device.shape), SP_AXIS, TP_AXIS),
            layer_ids=model.schedule.rank_kda_layer_ids(),
            num_slots=runtime.config.num_users,
        ),
    )


def _rank_state(mesh_device, runtime, caches, slots):
    """{(global layer, kind): [per-slot host tensor]} for every KDA carry and MLA KV slab this rank holds."""
    model = runtime.model
    state = {}
    for layer in model.schedule.rank_kda_layer_ids():
        per = [_kda_slot(mesh_device, caches.kda_states, s, layer) for s in slots]
        state[(layer, "kda_recurrent")] = [p[0] for p in per]
        state[(layer, "kda_convolution")] = [p[1] for p in per]
    kv = _kv_slots(caches.kvpe, mesh_device, model.schedule.num_mla_layers)
    first = model.first_layer_idx
    mla = [l for l in model.schedule.mla_layer_ids if first <= l < first + model.num_layers]
    for rank, layer in enumerate(mla):
        state[(layer, "kvpe")] = [kv[s][rank] for s in slots]
    return state


def _release(runtimes):
    """Every runtime's traces before any sub-device manager (the models share one mesh here; in the runner each rank is
    its own process), then each model's managers."""
    for r in runtimes:
        r.release_captures()  # the full capture and the ones for forwards with an empty tail
    for r in runtimes:
        r.release_trace()  # also the model's sub-device managers


@pytest.mark.parametrize(
    "traced, residual",
    [(False, "attnres"), (False, "plain"), (True, "attnres")],
    ids=["eager-attnres", "eager-plain", "traced-attnres"],
)
@_common
def test_k3_packed_pipeline_matches_one_rank(
    variant, config_only, mesh_device, device_params, num_links, weight_cache_path, traced, residual
):
    """Packed forwards split over two pipeline ranks (layers 0..11 and 12..15) must leave the same KDA carries and KV as
    one rank holding all 16 layers, with rank 0's packed activation -- the live AttnRes stream and its sealed snapshot,
    over both chunks' rows -- handed to rank 1 the way the runner's D2D socket hands it over.

    Rank 0 acks through a real D2H service: one 12 B (slot, start, end) record per chunk per layer, layer by layer in
    pack order, each after its chunk's KV write.

    Eager, plain residual stream: every layer on both ranks bit-exact against one rank -- the handoff itself is exact.
    Eager, AttnRes: rank 0 bit-exact (packing puts every chunk at the same position on both sides), rank 1 at
    PIPELINE_PCC (see there: the boundary settles AttnRes's deferred write differently). The one-rank reference runs
    first and is released before the ranks are built, so the mesh never holds both. Traced: the ranks replay their
    captures into slots 0..3 against the same two ranks' models run eagerly into slots 4..7, at TRACED_PCC."""
    assert_gate_mode_matches_adapter(variant, GATE_MODE)
    lengths, forwards = _packed_schedule()
    num_users = len(lengths)
    num_slots = num_users * (2 if traced else 1)
    config = _config(config_only)
    cache_path = _cache_path(mesh_device, weight_cache_path, PIPELINE_LAYERS)
    mesh_device.enable_program_cache()
    ids = _token_ids(config, num_users, max(lengths))

    def tokens(runtime, chunks):
        toks = []
        for c in chunks:
            real = [] if c.is_empty else ids[c.slot_id % num_users][c.actual_start : c.actual_end].tolist()
            toks.append(real + [0] * (CHUNK - len(real)))
        return runtime.make_forward_input(toks, [c.actual_start for c in chunks])

    runtime_cls = _PlainK3Runtime if residual == "plain" else TtKimiK3Runtime

    def rt(first, n, use_trace):
        return runtime_cls(
            mesh_device,
            config,
            {},
            _pipeline_rt_config(mesh_device, device_params, num_links, cache_path, first, n, num_slots, use_trace),
        )

    ref_state = None
    if not traced:
        ref = rt(0, PIPELINE_LAYERS, False)
        try:
            ref_caches = _pipeline_caches(mesh_device, config, ref)
            ref.compile(ref_caches)
            for chunks in forwards:
                ref.prefill_forward(tokens(ref, chunks), ref_caches, chunks)
            ttnn.synchronize_device(mesh_device)
            ref_state = _rank_state(mesh_device, ref, ref_caches, range(num_users))
        finally:
            _release([ref])
        del ref, ref_caches

    split = [(0, PIPELINE_SPLIT), (PIPELINE_SPLIT, PIPELINE_LAYERS - PIPELINE_SPLIT)]
    ranks = [rt(first, n, traced) for first, n in split]
    rank_caches = [_pipeline_caches(mesh_device, config, r) for r in ranks]
    d2h = ttnn.D2HStreamService(
        mesh_device,
        global_spec=None,
        fifo_size_bytes=16 * 1024,
        worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
        metadata_size_bytes=12,
        metadata_ring=True,
    )
    try:
        planes = 1 if residual == "plain" else 2
        assert ranks[1].activation_planes == planes, f"rank 1 should receive {planes} plane(s)"
        for r, caches in zip(ranks, rank_caches):
            r.compile(caches)
        acks_per_chunk = ranks[0]._packed_ack_count()
        if traced:
            ranks[0].set_d2h_ack_service(d2h)
            for r, caches in zip(ranks, rank_caches):
                r.capture_trace(caches)
            warm = _read_d2h_records(d2h, ranks[0].warmup_ack_count())
            logger.info(f"[pipeline] drained {len(warm)} warm-up D2H records")
            assert set(warm) == {(INVALID_SLOT, 0, 0)}, f"warm-up D2H records name a chunk: {set(warm)}"

        for f, chunks in enumerate(forwards):
            logger.info(f"[pipeline {'traced' if traced else 'eager'}] forward {f}: {chunks}")
            out = ranks[0].prefill_forward(tokens(ranks[0], chunks), rank_caches[0], chunks, d2h_service=d2h)
            act = ttnn.clone(out)  # what the D2D socket delivers: a copy of rank 0's per-chip activation
            if not traced:
                ttnn.deallocate(out)
            assert ranks[1].prefill_forward(act, rank_caches[1], chunks) is None
            # Layer by layer in pack order. Empty positions skip attention and send nothing, except under the full
            # capture (no capture of this real-chunk count: short of trace region), which sends (INVALID_SLOT, 0, 0).
            real = sum(not c.is_empty for c in chunks)
            full = traced and real < len(chunks) and real not in ranks[0]._controllers_by_real_count
            want = [
                (INVALID_SLOT, 0, 0) if c.is_empty else (c.slot_id, c.actual_start, c.actual_end)
                for _ in range(acks_per_chunk)
                for c in chunks
                if full or not c.is_empty
            ]
            got = _read_d2h_records(d2h, len(want))
            assert got == want, f"forward {f}: D2H records {got} != {want}"

        if traced:
            # Eager reference on the same two models (their host-scalar programs), slots 4..7.
            for chunks in forwards:
                shifted = [
                    c if c.is_empty else PrefillChunk(c.slot_id + num_users, c.actual_start, c.actual_end)
                    for c in chunks
                ]
                inp = tokens(ranks[0], shifted)
                h = ranks[0].model.forward_packed(inp, rank_caches[0].kvpe, shifted)
                ttnn.deallocate(inp)
                ranks[1].model.forward_packed(h, rank_caches[1].kvpe, shifted)
                ttnn.deallocate(h)
        ttnn.synchronize_device(mesh_device)

        failures = []
        for r, caches in zip(ranks, rank_caches):
            state = _rank_state(mesh_device, r, caches, range(num_slots))
            for (layer, kind), per_slot in sorted(state.items()):
                for u in range(num_users):
                    want = per_slot[u + num_users] if traced else ref_state[(layer, kind)][u]
                    got = per_slot[u]
                    diff = (got - want).abs().max().item()
                    pcc = _pcc(want, got)
                    logger.info(f"[pipeline] slot {u} {kind} layer {layer} max|diff| {diff:.3e} PCC {pcc:.6f}")
                    if traced:
                        bad = pcc < TRACED_PCC
                    elif residual == "plain" or layer < PIPELINE_SPLIT:
                        bad = diff != 0
                    else:
                        bad = pcc < PIPELINE_PCC
                    if bad:
                        failures.append(f"slot {u} {kind} layer {layer}: max|diff| {diff:.3e} PCC {pcc:.6f}")
        assert not failures, f"[pipeline] {len(failures)} mismatch(es):\n" + "\n".join(failures)
    finally:
        _release(ranks)
        d2h = None
