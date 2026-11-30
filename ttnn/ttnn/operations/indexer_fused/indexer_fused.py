# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""indexer_fused: the fused DSA indexer stem, the native C++ operation ttnn.indexer_fused (one program per chip).

Per device (s, t), D = 128, r = S/G:
    k        = layer_norm(sum_t' hidden[s,t'] @ wk[s,t'], eps) * k_norm_weight + k_norm_bias -> index_kv_cache (bf8)
    weights  = (sum_t' hidden[s,t'] @ weights_proj[s,t'])[t*r : (t+1)*r]                     (1, 1, r, H) bf16
    q        = heads(qr[s,t] @ wq_b)                                                           (1, H, r, 128) bf8
variant rope_hadamard (rope_tensors + rotation): interleaved RoPE on channels 0..63 of every key row and query head at
their positions, then @ rotation, before the bf8 cast.

The C++ operation (ttnn/cpp/ttnn/operations/indexer_fused) checks this support contract and refuses inputs outside it
with the same exceptions (UnsupportedAxisValue from ttnn.operations._op_contract, ValueError for caller errors). This
file keeps the contract tables and the public entry point.
"""

from __future__ import annotations

import ttnn
from ttnn.operations.ccl import Topology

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
    """Checks a call against the support contract and the caller errors without dispatching it: the checks
    ttnn.indexer_fused runs first, raising what it raises (UnsupportedAxisValue, ValueError)."""
    ttnn._ttnn.operations.indexer_fused.check_call(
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


# ---------------------------------------------------------------------------
# Public entry point: the registered C++ operation
# ---------------------------------------------------------------------------

indexer_fused = ttnn.indexer_fused
# The exchange scratch a call with the same arguments uses (pass it as scratch_tensor to skip the per-call allocation).
indexer_fused_scratch_tensor = ttnn.indexer_fused_scratch_tensor
