# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""swa_halo_attention: MiMo-V2-Flash sliding-window attention (window 128) fused with the SP halo exchange and the
update of the slot's 128-row KV ring, as one generic_op dispatch over a MeshProgramDescriptor.

Per chip (row i at position p_i, q head h, kv head h // 8, keys k in (p_i - 128, p_i], k >= 0, k < end):

    out[i, 128h:128h+128] = sum_k e^{s_k - m} v_k / (sum_k e^{s_k - m} + e^{sink_h - m}),  s_k = scale q[h,i].k_k

k | v of a key comes from this chip's kv, the SP peer's kv (over the fabric) or the slot's ring (k < start).
Afterwards the ring rows of positions [max(start, end - 128), end) hold their k | v (bfloat8_b) on both SP chips.
slot / start / end are device scalars: everything that depends on the chunk is derived on the device. See
op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .swa_halo_attention_program_descriptor import build_mesh_program_descriptor, persistent_state


def default_compute_kernel_config():
    """HiFi4, fp32 DEST accumulation, exact math. `compute_kernel_config=None` resolves to this."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# Registry model
# ---------------------------------------------------------------------------

# One problem shape: no shape-derived axis.
INPUT_TAGGERS = {}

SUPPORTED = {
    "dtype": [ttnn.bfloat16],
    "ring_dtype": [ttnn.bfloat8_b],
    "fp32_dest_acc_en": [True],
}

EXCLUSIONS = []

# The geometry the kernels are built for (per chip). Other head / window arguments are refused.
_SUPPORTED_HEADS = dict(num_q_heads=16, num_kv_heads=2, head_dim=192, v_head_dim=128)
_SUPPORTED_WINDOW = 128
_SP = 2


def _is_dram_interleaved(t):
    mc = t.memory_config()
    return mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _check_contract(
    q,
    kv,
    key_ring,
    value_ring,
    sink,
    slot,
    start,
    end,
    *,
    num_q_heads,
    num_kv_heads,
    head_dim,
    v_head_dim,
    window,
    chunk,
    cluster_axis,
    num_links,
):
    """Shape / placement / mesh contract: ValueError before any kernel runs."""
    name = "swa_halo_attention"
    qs, kvs, krs, vrs = (list(t.shape) for t in (q, kv, key_ring, value_ring))
    if num_kv_heads < 1 or num_q_heads % num_kv_heads != 0:
        raise ValueError(f"{name}: num_q_heads={num_q_heads} is not a multiple of num_kv_heads={num_kv_heads}")
    if len(qs) != 4 or qs[0] != 1 or qs[1] != num_q_heads or qs[3] != head_dim:
        raise ValueError(f"{name}: q must be [1, {num_q_heads}, R, {head_dim}], got {qs}")
    rows = qs[2]
    if kvs != [1, num_kv_heads, rows, head_dim + v_head_dim]:
        raise ValueError(f"{name}: kv must be [1, {num_kv_heads}, {rows}, {head_dim + v_head_dim}], got {kvs}")
    if len(krs) != 4 or krs[1:] != [num_kv_heads, window, head_dim]:
        raise ValueError(f"{name}: key_ring must be [slots, {num_kv_heads}, {window}, {head_dim}], got {krs}")
    if len(vrs) != 4 or vrs[1:] != [num_kv_heads, window, v_head_dim] or vrs[0] != krs[0]:
        raise ValueError(f"{name}: value_ring must be [{krs[0]}, {num_kv_heads}, {window}, {v_head_dim}], got {vrs}")
    if list(sink.shape) != [1, num_q_heads, 1, 1]:
        raise ValueError(f"{name}: sink must be [1, {num_q_heads}, 1, 1], got {list(sink.shape)}")
    for nm, t in (("slot", slot), ("start", start), ("end", end)):
        if list(t.shape) != [1, 1, 1, 1] or t.dtype != ttnn.uint32:
            raise ValueError(f"{name}: {nm} must be a [1, 1, 1, 1] uint32 device scalar, got {list(t.shape)} {t.dtype}")
    mesh_device = q.device()
    mesh_shape = tuple(mesh_device.shape)
    if cluster_axis not in range(len(mesh_shape)):
        raise ValueError(f"{name}: cluster_axis={cluster_axis} is not an axis of mesh {list(mesh_shape)}")
    sp = mesh_shape[cluster_axis]
    if sp != _SP:
        raise ValueError(f"{name}: mesh axis {cluster_axis} must be {_SP} chips long, got {sp}")
    if rows * sp != chunk:
        raise ValueError(f"{name}: R * SP = {rows} * {sp} != chunk={chunk}")
    if num_links < 1:
        raise ValueError(f"{name}: num_links must be >= 1, got {num_links}")
    for nm, t in (("q", q), ("kv", kv), ("sink", sink)):
        if not _is_dram_interleaved(t) or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"{name}: {nm} must be TILE, DRAM interleaved")
    for nm, t in (("key_ring", key_ring), ("value_ring", value_ring)):
        if t.layout != ttnn.TILE_LAYOUT or t.memory_config().buffer_type != ttnn.BufferType.DRAM:
            raise ValueError(f"{name}: {nm} must be TILE in DRAM")
    if sink.dtype != ttnn.float32:
        raise ValueError(f"{name}: sink must be float32, got {sink.dtype}")


def validate(
    q,
    kv,
    key_ring,
    value_ring,
    sink,
    slot,
    start,
    end,
    *,
    num_q_heads=16,
    num_kv_heads=2,
    head_dim=192,
    v_head_dim=128,
    window=128,
    chunk=5120,
    cluster_axis=0,
    num_links=2,
    compute_kernel_config=None,
):
    """Registry gate (NotImplementedError family) first, then the contract (ValueError)."""
    cfg = compute_kernel_config if compute_kernel_config is not None else default_compute_kernel_config()
    axes = {
        "dtype": q.dtype,
        "ring_dtype": key_ring.dtype,
        "fp32_dest_acc_en": bool(getattr(cfg, "fp32_dest_acc_en", True)),
    }
    tagger_inputs = (list(q.shape), list(kv.shape), list(key_ring.shape), list(value_ring.shape))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(tagger_inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"swa_halo_attention: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"swa_halo_attention: unsupported combination (refinement candidate): {exc}")
    if kv.dtype != q.dtype or value_ring.dtype != key_ring.dtype:
        raise UnsupportedAxisValue("swa_halo_attention: kv must match q's dtype and value_ring key_ring's")

    _check_contract(
        q,
        kv,
        key_ring,
        value_ring,
        sink,
        slot,
        start,
        end,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        window=window,
        chunk=chunk,
        cluster_axis=cluster_axis,
        num_links=num_links,
    )
    heads = dict(num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, v_head_dim=v_head_dim)
    if heads != _SUPPORTED_HEADS or window != _SUPPORTED_WINDOW or list(q.shape)[2] % 32 != 0:
        raise UnsupportedAxisValue(
            f"swa_halo_attention: kernels are built for {_SUPPORTED_HEADS}, window {_SUPPORTED_WINDOW}; got {heads}, "
            f"window {window}"
        )


def swa_halo_attention(
    q: ttnn.Tensor,
    kv: ttnn.Tensor,
    key_ring: ttnn.Tensor,
    value_ring: ttnn.Tensor,
    sink: ttnn.Tensor,
    slot: ttnn.Tensor,
    start: ttnn.Tensor,
    end: ttnn.Tensor,
    *,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 192,
    v_head_dim: int = 128,
    scale: float = 192**-0.5,
    window: int = 128,
    chunk: int = 5120,
    cluster_axis: int = 0,
    num_links: int = 2,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
) -> ttnn.Tensor:
    validate(
        q,
        kv,
        key_ring,
        value_ring,
        sink,
        slot,
        start,
        end,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        window=window,
        chunk=chunk,
        cluster_axis=cluster_axis,
        num_links=num_links,
        compute_kernel_config=compute_kernel_config,
    )
    if compute_kernel_config is None:
        compute_kernel_config = default_compute_kernel_config()

    mesh_device = q.device()
    rows = q.shape[2]
    state = persistent_state(mesh_device, num_kv_heads=num_kv_heads, kv_width=head_dim + v_head_dim)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, rows, num_q_heads * v_head_dim]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        mesh_device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    mesh_program = build_mesh_program_descriptor(
        q,
        kv,
        key_ring,
        value_ring,
        sink,
        slot,
        start,
        end,
        out,
        state,
        scale=scale,
        cluster_axis=cluster_axis,
        num_links=num_links,
        compute_kernel_config=compute_kernel_config,
    )
    return ttnn.generic_op(
        [q, kv, key_ring, value_ring, sink, slot, start, end, state.scratch, state.masks, out], mesh_program
    )
