# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for swa_halo_attention (frozen once committed: fix the op, never the test).

The op has exactly one problem shape, so instead of several shapes this varies the chunk geometry, which is
where a fused halo / ring op goes wrong (all of it decided on the device from the slot / start / end scalars):
- a first chunk (no ring), a full steady-state chunk reading the ring, a partial chunk whose end is not
  32-aligned (ring tiles merged row by row), an SP-wrapped start (an SP row holds two runs), a start whose
  first run is shorter than the window (the other row's halo reaches into the ring), and a chunk with fewer
  than 128 real positions;
- the model's call order on one slot, so a call reads the ring the previous call wrote on the device.
Every chip gets different data (torch.manual_seed(42) through the shared Case generator).

Gate (eval/golden_tests/swa_halo_attention/helpers.check_call): PCC >= helpers.TOLERANCES (0.99999) over the
real rows of all 8 chips against the fp64 reference, relative RMS <= DEFAULT_TOLERANCES[(bfloat16, True)],
every output value finite, written ring rows within one bfloat8_b step, every other ring row and slot
bit-identical.
"""

import pytest
import ttnn

from eval.metrics import DEFAULT_TOLERANCES, Tolerance
from eval.golden_tests.swa_halo_attention.helpers import TOLERANCES, Case, run_case
from ttnn.operations.swa_halo_attention.perf_experiments.softmax_pass_fusion2.op import swa_halo_attention

MESH_SHAPE = (2, 4)
TOL = Tolerance(pcc=TOLERANCES[(ttnn.bfloat8_b, True)], rms=DEFAULT_TOLERANCES[(ttnn.bfloat16, True)][1])

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
]

CHUNKS = {
    "first_chunk": (0, 0, 5120),
    "steady_state": (1, 5120, 10240),
    "partial_unaligned_end": (1, 5120, 9000),
    "sp_wrapped_start": (0, 1280, 6400),
    "short_first_run": (1, 2496, 7616),
    "under_window": (0, 0, 50),
}


@pytest.mark.parametrize("chunk", list(CHUNKS.values()), ids=list(CHUNKS.keys()))
def test_swa_halo_attention_chunk(mesh_device, chunk):
    import torch

    torch.manual_seed(42)
    slot, start, end = chunk
    case = Case(mesh_device, seed=42, slot=slot, start=start, end=end)
    out = run_case(swa_halo_attention, case, tolerance=TOL)
    ttnn.deallocate(out)


def test_swa_halo_attention_sequence(mesh_device):
    import torch

    """The model's chunk order on slot 0: each call reads the ring rows the previous call wrote."""
    torch.manual_seed(42)
    seq = [(0, 0, 5120), (0, 5120, 10240), (0, 10240, 12345)]
    case = Case(mesh_device, seed=43, slot=seq[0][0], start=seq[0][1], end=seq[0][2])
    for i, (slot, start, end) in enumerate(seq):
        if i:
            case.stage(slot=slot, start=start, end=end)
        out = run_case(swa_halo_attention, case, tolerance=TOL)
        ttnn.deallocate(out)


def test_swa_halo_attention_default_config_and_refusals(mesh_device, expect_error):
    """compute_kernel_config=None resolves to the exported default; contract violations raise before any kernel."""
    from ttnn.operations.swa_halo_attention.perf_experiments.softmax_pass_fusion2.op import (
        default_compute_kernel_config,
    )

    cfg = default_compute_kernel_config()
    assert cfg.math_fidelity == ttnn.MathFidelity.HiFi4 and cfg.fp32_dest_acc_en and not cfg.math_approx_mode
    case = Case(mesh_device, seed=44, slot=0, start=0, end=5120)
    out = swa_halo_attention(*case.args())  # every keyword at its default
    ttnn.deallocate(out)
    with expect_error((ValueError, RuntimeError), "swa_halo_attention"):
        swa_halo_attention(*case.args(), num_kv_heads=4)
    with expect_error((ValueError, RuntimeError), "swa_halo_attention"):
        swa_halo_attention(*case.args(), chunk=4096)
    with expect_error((ValueError, RuntimeError), "swa_halo_attention"):
        swa_halo_attention(*case.args(), cluster_axis=1)
