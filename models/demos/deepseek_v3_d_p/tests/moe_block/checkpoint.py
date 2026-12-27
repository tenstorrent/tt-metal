# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Model-independent scoring and load accounting for recorded MoE calls."""

import math

import torch

import ttnn
from tt_py_test_utils_common.measure.accuracy import nrmse, pcc


def routing_counts(head, num_experts: int, chips: int) -> torch.Tensor:
    """Per-(chip, local_expert) planned real-token counts from moe_head.counts."""
    epc = num_experts // chips
    return torch.stack(
        [
            ttnn.to_torch(d).reshape(-1)[i * epc : (i + 1) * epc].to(torch.int64)
            for i, d in enumerate(ttnn.get_device_tensors(head.counts))
        ]
    )


def owner_loads(counts):
    """Read each active expert once and round its assigned rows to 32-token tiles."""
    active = (counts > 0).sum(1)
    assignments = counts.sum(1)
    tiles = ((counts + 31) // 32).sum(1)
    return dict(
        active=int(active.sum()),
        max_active=int(active.max()),
        max_load=int(assignments.max()),
        tiles=int(tiles.sum()),
        active_per_chip=active.tolist(),
        assignments_per_chip=assignments.tolist(),
        tiles_per_chip=tiles.tolist(),
    )


def block_accuracy(actual, expected, packed_expected=None):
    """Score one device result against checkpoint and stored weights outside the timed region."""
    actual, expected = actual.flatten(), expected.flatten()
    result = dict(accuracy_precision="fp64", pcc=float(pcc(expected, actual)), nrmse=float(nrmse(expected, actual)))
    if packed_expected is not None:
        packed = packed_expected.flatten()
        # Least-squares error after fitting a single gain and bias to the full output.
        # This is a diagnostic for this fixed output. It never feeds back into the gate.
        ref = expected.double()
        variance, mean = float(ref.var(correction=0)), float(ref.mean())
        energy = variance + mean * mean
        residual = variance * max(0.0, 1.0 - result["pcc"] ** 2)
        result.update(
            best_affine_nrmse=math.sqrt(residual / energy) if energy else 0.0,
            packed_pcc=float(pcc(packed, actual)),
            packed_nrmse=float(nrmse(packed, actual)),
            conversion_nrmse=float(nrmse(expected, packed)),
        )
    return result
