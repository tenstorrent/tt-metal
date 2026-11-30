# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared case building for the indexer_fused pre-migration suite.

Every case is an ``IndexerCase`` of the golden suite (``eval/golden_tests/indexer_fused/helpers.py``): its host data,
its device tensors built the way the models build them, and its independent pure-torch reference
(``pytorch_indexer_fused`` + the block-cyclic cache model) with the golden tolerances. The operation itself is always
the acceptance suite's ``indexer_fused_op`` entry, passed in as ``op``.
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests.indexer_fused.helpers import (
    NUM_LAYERS,
    IndexerCase,
    cell_feasible,
    create_index_cache,
    create_rope_tables,
    create_ttnn_input_tensor,
    create_ttnn_replicated,
    create_position,
    device_torch,
)
from eval.golden_tests.indexer_fused.topology import ring_mock_meshes, system_mesh_shape

# Per-device (hidden_shape, wq_b_shape) of the golden INPUTS models.
K31 = (1792, 1536, 4096)  # Kimi K3.1: 32 heads, NoPE in production
GLM = (1536, 2048, 4096)  # GLM-5.3: 32 heads, q_lora 2048
DS = (1792, 1536, 8192)  # DeepSeek-V3.2: 64 heads


def inputs_of(S, model):
    hs, q, n = model
    return ((1, 1, S, hs), (q, n))


BASE_AXES = dict(
    dtype=ttnn.bfloat16,
    weight_dtype=ttnn.bfloat8_b,
    layout=ttnn.TILE_LAYOUT,
    variant="nope",
    fp32_dest_acc_en=False,
    sp_axis=0,
    topology=ttnn.Topology.Linear,
    num_links=1,
)

ARG_NAMES = (
    "hidden_states",
    "qr",
    "wk",
    "k_norm_weight",
    "k_norm_bias",
    "wq_b",
    "weights_proj",
    "index_kv_cache",
    "slot_idx",
    "kv_actual_global",
    "valid_global",
)

# The 1-row x 4 / 4 x 1 snake rings of a 4-chip box without wrap links (a TP group of 4, as in production).
RING_1X4 = (1, 4)
RING_4X1 = (4, 1)


def mesh_skip_reason(mesh_shape, inputs, axes, *, distinct_topology=True):
    """None when this cluster can open `mesh_shape` and run the cell on it, else why not. With
    distinct_topology=False a Ring over a 2-device TP group (which the op accepts and runs as the line, but the golden
    suite prunes as no distinct topology) is kept."""
    shape = tuple(mesh_shape or system_mesh_shape())
    if shape != tuple(system_mesh_shape()) and shape not in [s for s, _ in ring_mock_meshes()]:
        return f"mesh {shape} is neither the system mesh {system_mesh_shape()} nor a ring this cluster can close"
    if not distinct_topology and axes["topology"] == ttnn.Topology.Ring:
        axes = {**axes, "topology": ttnn.Topology.Linear}
    return cell_feasible(inputs, axes, shape)


def make_case(mesh, inputs, op, *, seed=0, extras=None, distinct_topology=True, **overrides):
    axes = {**BASE_AXES, **overrides}
    why = mesh_skip_reason(tuple(mesh.shape), inputs, axes, distinct_topology=distinct_topology)
    if why is not None:
        pytest.skip(why)
    return IndexerCase(inputs, mesh_device=mesh, extras={"seed": seed, **(extras or {})}, op=op, **axes)


def call_args(case, **overrides):
    """(args, kwargs) of the case's call, with keyword overrides; an override named after a positional argument
    replaces that argument."""
    args = [
        case.tt_hidden,
        case.tt_qr,
        case.tt_wk,
        case.tt_k_norm_weight,
        case.tt_k_norm_bias,
        case.tt_wq_b,
        case.tt_weights_proj,
        case.tt_cache,
        case.tt_slot,
        case.tt_kv_actual,
        case.tt_valid,
    ]
    kwargs = dict(
        layer_idx=case.layer,
        num_layers=NUM_LAYERS,
        sp_axis=case.sp_axis,
        tp_axis=case.tp_axis,
        epsilon=case.epsilon,
        rope_tensors=case.tt_rope,
        rotation=case.tt_rotation,
        topology=case.topology,
        num_links=case.num_links,
        compute_kernel_config=case.compute_kernel_config,
    )
    for name, value in overrides.items():
        if name in ARG_NAMES:
            args[ARG_NAMES.index(name)] = value
        else:
            kwargs[name] = value
    return args, kwargs


def expected_dispatches(op):
    """One ttnn.generic_op per source call; none on the native route (its guard forbids them)."""
    return 1 if op.mode == "source" else 0


def check_contract(case, output):
    """What check_outputs does not: both outputs DRAM interleaved, on the inputs' mesh."""
    q, w = output
    for name, t in (("q", q), ("weights", w)):
        mc = t.memory_config()
        assert mc.buffer_type == ttnn.BufferType.DRAM, f"{name}: {mc}"
        assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"{name}: {mc}"
        assert tuple(t.device().shape) == case.mesh_shape, f"{name} is not on the inputs' mesh"


def call_checked(case, op, chunk=None, **overrides):
    """Run one call of `case` (after loading schedule entry `chunk` when given) and check q, weights and the cache
    write against the reference. Returns the output."""
    if chunk is not None:
        case.load_chunk(chunk)
    before = case.read_cache()
    args, kwargs = call_args(case, **overrides)
    out = op(*args, **kwargs)
    assert op.last_dispatches == expected_dispatches(op)
    check_contract(case, out)
    case.check(out, case.chunk, before)
    return out


def run_schedule(case, op):
    """The golden three-chunk schedule (aligned full, partial with a non-tile-aligned end, rotated continuation)."""
    for chunk in range(len(case.schedule)):
        call_checked(case, op, chunk)


def new_activations(case, seed):
    """Refill hidden_states / qr in place with new random data (same buffers)."""
    g = torch.Generator().manual_seed(seed)
    R, C = case.mesh_shape
    hidden = torch.randn((R, C, *case.shapes["hidden_states"]), generator=g)
    qr = torch.randn((R, C, *case.shapes["qr"]), generator=g)
    case.set_data(hidden=hidden, qr=qr)


def stack(per_device, mesh_shape):
    R, C = mesh_shape
    return torch.stack([torch.stack([per_device[(r, c)] for c in range(C)]) for r in range(R)])


def fresh_device_args(case, **overrides):
    """(args, kwargs, cache) for a call on freshly allocated device tensors holding the case's host data (and a fresh
    cache holding the case's current cache contents), so every bound call runs on new buffers."""
    mesh = case.mesh
    cache_host = stack(case.read_cache(), case.mesh_shape)
    hidden = create_ttnn_input_tensor(case.hidden, mesh, dtype=case.dtype, layout=case.layout)
    qr = create_ttnn_input_tensor(case.qr, mesh, dtype=case.dtype, layout=case.layout)
    wk = create_ttnn_input_tensor(case.wk, mesh, dtype=case.weight_dtype, layout=case.layout)
    wp = create_ttnn_input_tensor(case.weights_proj, mesh, dtype=ttnn.bfloat16, layout=case.layout)
    wq_b = create_ttnn_replicated(case.wq_b, mesh, dtype=case.weight_dtype, layout=case.layout)
    gamma = create_ttnn_replicated(case.k_norm_weight, mesh, dtype=ttnn.bfloat16)
    beta = create_ttnn_replicated(case.k_norm_bias, mesh, dtype=ttnn.bfloat16)
    cache = create_index_cache(cache_host, mesh)
    kv, valid = case.schedule[case.chunk]
    slot, kv_t, valid_t = create_position(case.slot, mesh), create_position(kv, mesh), create_position(valid, mesh)
    rope = rotation = None
    if case.rope is not None:
        rope = create_rope_tables(*case.rope, mesh, sp_axis=case.sp_axis, chunk_local=case.S)
        rotation = create_ttnn_replicated(case.rotation.reshape(1, 1, 128, 128), mesh, dtype=ttnn.bfloat16)
    args = [hidden, qr, wk, gamma, beta, wq_b, wp, cache, slot, kv_t, valid_t]
    _, kwargs = call_args(case, rope_tensors=rope, rotation=rotation, **overrides)
    return args, kwargs, cache


def check_fresh(case, output, cache, before):
    """check_outputs + check_cache of a call made on fresh_device_args."""
    from eval.golden_tests.indexer_fused.helpers import cache_writes, check_cache, check_outputs, pytorch_indexer_fused

    kv, valid = case.schedule[case.chunk]
    q, w, keys = pytorch_indexer_fused(
        case.hidden,
        case.qr,
        case.wk,
        case.k_norm_weight,
        case.k_norm_bias,
        case.wq_b,
        case.weights_proj,
        sp_axis=case.sp_axis,
        kv_actual=kv,
        epsilon=case.epsilon,
        rope=case.rope,
        rotation=case.rotation,
    )
    writes = cache_writes(keys, sp_axis=case.sp_axis, mesh_shape=case.mesh_shape, kv_actual=kv, valid_global=valid)
    check_contract(case, output)
    check_outputs(
        output,
        q,
        w,
        shapes=case.shapes,
        mesh_shape=case.mesh_shape,
        fp32_dest_acc_en=case.fp32_dest_acc_en,
        extras=case.extras,
        chunk=case.chunk,
    )
    check_cache(
        device_torch(cache, case.mesh_shape),
        before,
        writes,
        slot=case.slot,
        layer=case.layer,
        fp32_dest_acc_en=case.fp32_dest_acc_en,
        extras=case.extras,
        chunk=case.chunk,
    )
