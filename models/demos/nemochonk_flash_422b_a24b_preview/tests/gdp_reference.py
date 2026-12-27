# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host packing and single-device scan for GDP block comparisons."""

from dataclasses import replace

import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.kda.config import kimi_k3_program_config
from models.demos.deepseek_v3_d_p.tt.kda.recurrence import KDARecurrence

from ..tt.gdp_block import STEPS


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
        replace(donor.recurrence, local_scan_strategy="direct"),
        sequence_parallel_axis=0,
        sequence_sharded=False,
        local_rows=STEPS * rows,
        heads=heads,
        key_dim=128,
        value_dim=64,
    )
