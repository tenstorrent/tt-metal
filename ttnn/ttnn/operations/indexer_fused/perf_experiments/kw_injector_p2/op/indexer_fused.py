# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""indexer_fused: the fused DSA indexer stem as one generic_op on a MeshProgramDescriptor per call.

Per device (s, t), D = 128, r = S/G:
    k        = layer_norm(sum_t' hidden[s,t'] @ wk[s,t'], eps) * k_norm_weight + k_norm_bias -> index_kv_cache (bf8)
    weights  = (sum_t' hidden[s,t'] @ weights_proj[s,t'])[t*r : (t+1)*r]                     (1, 1, r, H) bf16
    q        = heads(qr[s,t] @ wq_b)                                                           (1, H, r, 128) bf8
variant rope_hadamard (rope_tensors + rotation): interleaved RoPE on channels 0..63 of every key row and query head at
their positions, then @ rotation, before the bf8 cast.
See op_design.md (regimes R0, R1) for the work split and the rows-scattered fabric reduce-scatter.
"""

from __future__ import annotations

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.ccl import Topology

from . import indexer_fused_program_descriptor as _pd
from .indexer_fused_program_descriptor import (
    D,
    Exchange,
    MeshResources,
    Plan,
    call_dtypes,
    create_mesh_program_descriptor,
    discover_links,
)

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — none: every axis is read from the call.
# ---------------------------------------------------------------------------
INPUT_TAGGERS = {}

# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------
SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "weight_dtype": [ttnn.bfloat8_b, ttnn.bfloat16],
    "layout": [ttnn.TILE_LAYOUT],
    "variant": ["nope", "rope_hadamard"],
    "fp32_dest_acc_en": [False, True],
    "sp_axis": [0, 1],
    "topology": [Topology.Linear, Topology.Ring],
    "num_links": [1, 2],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------
EXCLUSIONS = []


def default_compute_kernel_config():
    """The precision floor when the caller passes none: HiFi2, fp32 DEST accumulation."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True
    )


def _variant(rope_tensors, rotation):
    if rope_tensors is None and rotation is None:
        return "nope"
    if rope_tensors is not None and rotation is not None:
        return "rope_hadamard"
    raise ValueError("indexer_fused: rope_tensors and rotation must be given together")


def _resolve_links(hidden_states, sp_axis, topology, num_links):
    mesh = hidden_states.device()
    G = tuple(mesh.shape)[1 - sp_axis]
    ring = topology == Topology.Ring and G >= 3
    l_disc = discover_links(mesh, sp_axis, ring)
    links = l_disc if num_links is None else num_links
    return mesh, ring, l_disc, links


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------
def validate(
    hidden_states,
    qr,
    wk,
    k_norm_weight,
    k_norm_bias,
    wq_b,
    weights_proj,
    index_kv_cache,
    slot_idx,
    kv_actual_global,
    valid_global,
    *,
    layer_idx,
    num_layers,
    sp_axis,
    tp_axis,
    epsilon=1e-6,
    rope_tensors=None,
    rotation=None,
    topology=Topology.Linear,
    num_links=None,
    compute_kernel_config=None,
):
    if sp_axis not in (0, 1) or tp_axis != 1 - sp_axis:
        raise ValueError(f"indexer_fused: tp_axis must be 1 - sp_axis, got sp_axis={sp_axis}, tp_axis={tp_axis}")
    variant = _variant(rope_tensors, rotation)
    cfg = compute_kernel_config or default_compute_kernel_config()
    _, _, l_disc, links = _resolve_links(hidden_states, sp_axis, topology, num_links)
    axes = {
        "dtype": hidden_states.dtype,
        "weight_dtype": wq_b.dtype,
        "layout": hidden_states.layout,
        "variant": variant,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "sp_axis": sp_axis,
        "topology": topology,
        "num_links": links,
    }
    inputs = (tuple(hidden_states.shape), tuple(wq_b.shape))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"indexer_fused: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"indexer_fused: unsupported combination (refinement candidate): {exc}")

    # Caller errors: requests the live cluster or the operands cannot satisfy.
    if links > l_disc:
        raise ValueError(f"indexer_fused: num_links={links} but only {l_disc} usable link(s) per hop")
    mesh = hidden_states.device()
    G = tuple(mesh.shape)[tp_axis]
    hs = list(hidden_states.shape)
    if len(hs) != 4 or hs[0] != 1 or hs[1] != 1:
        raise ValueError(f"indexer_fused: hidden_states must be (1, 1, S, Hs), got {hs}")
    S, Hs = hs[2], hs[3]
    if S % (32 * G) or Hs % 32:
        raise ValueError(f"indexer_fused: S={S} must split into whole tiles over G={G}, Hs={Hs} must be tile-aligned")
    Q, HD = list(wq_b.shape)[-2:]
    if Q % 32 or HD % (32 * D):
        raise ValueError(f"indexer_fused: wq_b must be (Q, H*128) with H % 32 == 0, got {list(wq_b.shape)}")
    H = HD // D
    expect = {
        "qr": (qr, [1, 1, S // G, Q]),
        "wk": (wk, [Hs, D]),
        "weights_proj": (weights_proj, [Hs, H]),
    }
    if variant == "rope_hadamard":
        try:
            rope = {k: rope_tensors[k] for k in ("cos_matrix", "sin_matrix", "trans_matrix")}
        except (KeyError, TypeError) as exc:
            raise ValueError("indexer_fused: rope_tensors needs cos_matrix, sin_matrix and trans_matrix") from exc
        expect["cos_matrix"] = (rope["cos_matrix"], [64])
        expect["sin_matrix"] = (rope["sin_matrix"], [64])
        expect["trans_matrix"] = (rope["trans_matrix"], [32, 32])
        expect["rotation"] = (rotation, [D, D])
        for name in ("cos_matrix", "sin_matrix", "trans_matrix", "rotation"):
            t = expect[name][0]
            mc = t.memory_config()
            if (
                t.dtype != ttnn.bfloat16
                or t.layout != ttnn.TILE_LAYOUT
                or mc.buffer_type != ttnn.BufferType.DRAM
                or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            ):
                raise ValueError(f"indexer_fused: {name} must be bfloat16 TILE DRAM interleaved")
    for name, (tensor, shape) in expect.items():
        if list(tensor.shape)[-len(shape) :] != shape:
            raise ValueError(f"indexer_fused: {name} must be {shape}, got {list(tensor.shape)}")
    if wk.dtype != wq_b.dtype:
        raise ValueError("indexer_fused: wk and wq_b must share weight_dtype")
    for name, t in (("k_norm_weight", k_norm_weight), ("k_norm_bias", k_norm_bias)):
        if t.layout != ttnn.TILE_LAYOUT or int(list(t.shape)[-1]) != D:
            raise ValueError(f"indexer_fused: {name} must be ({D},) TILE")
    cs = list(index_kv_cache.shape)
    if (
        index_kv_cache.dtype != ttnn.bfloat8_b
        or index_kv_cache.layout != ttnn.TILE_LAYOUT
        or len(cs) != 4
        or cs[3] != D
        or cs[2] % 32
        or cs[0] % num_layers
        or not (0 <= layer_idx < num_layers)
        or index_kv_cache.memory_config().buffer_type != ttnn.BufferType.DRAM
    ):
        raise ValueError(
            f"indexer_fused: index_kv_cache must be (U*L, 1, T_local, 128) bfloat8_b TILE in DRAM, got {cs}"
        )
    for name, t in (
        ("hidden_states", hidden_states),
        ("qr", qr),
        ("wk", wk),
        ("wq_b", wq_b),
        ("weights_proj", weights_proj),
    ):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError(f"indexer_fused: {name} must be DRAM interleaved")


_PLAN_CACHE = {}
_RES_CACHE = {}  # one MeshResources per mesh: counters and mailboxes, never freed by a later call


def indexer_fused(
    hidden_states: ttnn.Tensor,
    qr: ttnn.Tensor,
    wk: ttnn.Tensor,
    k_norm_weight: ttnn.Tensor,
    k_norm_bias: ttnn.Tensor,
    wq_b: ttnn.Tensor,
    weights_proj: ttnn.Tensor,
    index_kv_cache: ttnn.Tensor,
    slot_idx: ttnn.Tensor,
    kv_actual_global: ttnn.Tensor,
    valid_global: ttnn.Tensor,
    *,
    layer_idx: int,
    num_layers: int,
    sp_axis: int,
    tp_axis: int,
    epsilon: float = 1e-6,
    rope_tensors: dict | None = None,
    rotation: ttnn.Tensor | None = None,
    topology=Topology.Linear,
    num_links: int | None = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
):
    validate(
        hidden_states,
        qr,
        wk,
        k_norm_weight,
        k_norm_bias,
        wq_b,
        weights_proj,
        index_kv_cache,
        slot_idx,
        kv_actual_global,
        valid_global,
        layer_idx=layer_idx,
        num_layers=num_layers,
        sp_axis=sp_axis,
        tp_axis=tp_axis,
        epsilon=epsilon,
        rope_tensors=rope_tensors,
        rotation=rotation,
        topology=topology,
        num_links=num_links,
        compute_kernel_config=compute_kernel_config,
    )
    cfg = compute_kernel_config or default_compute_kernel_config()
    mesh, ring, _, links = _resolve_links(hidden_states, sp_axis, topology, num_links)
    _, _, S, Hs = list(hidden_states.shape)
    Q, HD = list(wq_b.shape)[-2:]
    H = HD // D
    rope = _variant(rope_tensors, rotation) == "rope_hadamard"

    if id(mesh) not in _RES_CACHE:
        _RES_CACHE[id(mesh)] = (mesh, MeshResources(mesh))
    res = _RES_CACHE[id(mesh)][1]
    dtypes = call_dtypes(hidden_states, qr, wk, weights_proj, k_norm_weight)
    pkey = (
        id(mesh),
        S,
        Hs,
        Q,
        H,
        sp_axis,
        ring,
        links,
        tuple(str(v) for v in dtypes.values()),
        rope,
        bool(_pd.KWP.get("TWO")),
    )
    if pkey not in _PLAN_CACHE:
        _PLAN_CACHE[pkey] = (
            mesh,
            Plan(mesh, S=S, Hs=Hs, Q=Q, H=H, sp_axis=sp_axis, ring=ring, num_links=links, dtypes=dtypes, rope=rope),
        )
    plan = _PLAN_CACHE[pkey][1]
    xch = Exchange(plan)

    G = plan.G
    q_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, H, S // G, D]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    w_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, S // G, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rope_args = {}
    if rope:
        rope_args = {
            "cos": rope_tensors["cos_matrix"],
            "sin": rope_tensors["sin_matrix"],
            "trans": rope_tensors["trans_matrix"],
            "rot": rotation,
        }
    desc = create_mesh_program_descriptor(
        plan,
        res,
        xch,
        hidden=hidden_states,
        qr=qr,
        wk=wk,
        gamma=k_norm_weight,
        beta=k_norm_bias,
        wq_b=wq_b,
        wp=weights_proj,
        cache=index_kv_cache,
        slot=slot_idx,
        kv=kv_actual_global,
        valid=valid_global,
        q_out=q_out,
        w_out=w_out,
        layer_idx=layer_idx,
        num_layers=num_layers,
        epsilon=epsilon,
        math_fidelity=cfg.math_fidelity,
        fp32_dest_acc_en=bool(cfg.fp32_dest_acc_en),
        **rope_args,
    )
    ttnn.generic_op(
        [
            hidden_states,
            qr,
            wk,
            k_norm_weight,
            k_norm_bias,
            wq_b,
            weights_proj,
            index_kv_cache,
            slot_idx,
            kv_actual_global,
            valid_global,
            *rope_args.values(),
            xch.scratch,
            res.mailbox,
            q_out,
            w_out,
        ],
        desc,
    )
    return q_out, w_out
