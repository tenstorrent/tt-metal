# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash's three updates per token on the K3.1 KDA recurrence engine."""

from dataclasses import replace

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.config import kimi_k3_program_config
from models.demos.deepseek_v3_d_p.tt.kda.recurrence import KDARecurrence

from .norm import compute_config

# The shared scalar-gate scan supports token updates crossing tile boundaries.
# Each token decays on the first update and produces a query on the third.
STEPS = 3


def scan_inputs(q, k, v, decay, beta):
    """Host packer for the local scan. Inactive rows have zero keys and zero decay logits."""
    t, h, _ = q.shape
    if (
        q.shape != (t, h, 128)
        or k.shape != (t, h, 3, 128)
        or v.shape != (t, h, 3, 64)
        or beta.shape != (t, h, 3)
        or decay.shape != (t, h)
        or t * STEPS % 32
    ):
        raise ValueError("Unexpected Flash recurrence geometry")

    queries = torch.zeros(t, h, STEPS, 128, device=q.device, dtype=q.dtype)
    queries[:, :, 2] = q
    gates = torch.zeros_like(beta)
    gates[:, :, 0] = decay
    return {
        name: x.transpose(1, 2).reshape(1, t * STEPS, -1).contiguous()
        for name, x in dict(q=queries, k=k, v=v, gate=gates, beta=beta).items()
    }


def local_recurrence(device, *, rows=640, heads=10):
    """Direct scan on a complete chronological input for each local head."""
    donor = kimi_k3_program_config(active_seq_len_local=rows, tp_ccl_topology=ttnn.Topology.Ring)
    return KDARecurrence(
        device,
        # Three local 128×64 heads and 7,680 scan rows fit within 448 KiB/core.
        # Keep the donor's DRAM fallback for larger workloads.
        replace(donor.recurrence, local_scan_strategy="direct", preparation_l1_bytes_per_core=448 * 1024),
        sequence_parallel_axis=0,
        sequence_sharded=False,
        local_rows=STEPS * rows,
        heads=heads,
        key_dim=128,
        value_dim=64,
    )


def gate_and_norm(output, projected, gamma, *, eps, gate_column_offset=0):
    """Use the third update, then SiLU gating and head-wise RMSNorm. Return token-major rows."""
    return ttnn.experimental.kda.sigmoid_gated_rms_norm(
        output,
        projected,
        gamma,
        num_heads=gamma.shape[0],
        epsilon=eps,
        compute_kernel_config=compute_config(output.device()),
        output_dtype=ttnn.bfloat16,
        gate_column_offset=gate_column_offset,
        silu_gate=True,
        gate_before_norm=True,
        input_row_stride=STEPS,
        input_row_offset=2,
    )
