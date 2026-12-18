# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MiMo trial on two independent SP pairs with original per-chip geometry and FP64 checks."""

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention import helpers as golden
from eval.golden_tests.swa_halo_attention import test_regression as regression
from eval.metrics import DEFAULT_TOLERANCES, Tolerance
from ttnn.operations import swa_halo_attention as api

pytestmark = pytest.mark.parametrize(
    "mesh_device,device_params",
    [pytest.param((2, 2), {"fabric_config": ttnn.FabricConfig.FABRIC_2D, "trace_region_size": 8 << 20}, id="qb2")],
    indirect=True,
)

TOL = Tolerance(pcc=golden.TOLERANCES[(ttnn.bfloat8_b, True)], rms=DEFAULT_TOLERANCES[(ttnn.bfloat16, True)][1])


def checked(case):
    return golden.run_case(api.swa_halo_attention, case, tolerance=TOL)


def test_steady(mesh_device):
    """Read the old ring and replace the final 128 positions on both replicas."""
    out = checked(golden.Case(mesh_device, seed=42, slot=1, start=5120, end=10240))
    ttnn.deallocate(out)


def test_partial_and_wrapped(mesh_device):
    """Exercise each boundary with the unchanged unit-test shapes."""
    for slot, start, end in [(1, 5120, 9000), (0, 1280, 6400), (1, 2496, 7616), (0, 0, 50)]:
        out = checked(golden.Case(mesh_device, seed=42, slot=slot, start=start, end=end))
        ttnn.deallocate(out)


def test_changed_addresses(mesh_device):
    """Use disjoint live inputs in A/B/A order. A fresh output must never alias a held result."""
    first = golden.Case(mesh_device, seed=101, slot=0, start=0, end=5120)
    second = golden.Case(mesh_device, seed=102, slot=1, start=0, end=3072)
    assert all(x.buffer_address() != y.buffer_address() for x, y in zip(first.args(), second.args()))
    ttnn.synchronize_device(mesh_device)
    mesh_device.clear_program_cache()
    mesh_device.enable_program_cache()
    assert mesh_device.num_program_cache_entries() == 0
    live = []
    for case in (first, second, first):
        live.append(checked(case))
    assert len({t.buffer_address() for t in live}) == 3


def test_refusals(mesh_device, expect_error):
    cfg = api.default_compute_kernel_config()
    assert cfg.math_fidelity == ttnn.MathFidelity.HiFi4 and cfg.fp32_dest_acc_en and not cfg.math_approx_mode
    case = golden.Case(mesh_device, seed=44, slot=0, start=0, end=5120)
    for wrong in ({"num_kv_heads": 4}, {"chunk": 4096}, {"cluster_axis": 2}, {"num_links": 0}):
        # Axis 1 would be valid on a square mesh. Axis 2 is outside both supported topologies.
        with expect_error((ValueError, RuntimeError), "swa_halo_attention"):
            api.swa_halo_attention(*case.args(), **wrong)


def test_scale_refusals(mesh_device, expect_error):
    """The source packs scale and its reciprocal as float32 before dispatch."""
    case = golden.Case(mesh_device, seed=44, slot=0, start=0, end=5120)
    for scale in (0.0, -0.0):
        with expect_error(ZeroDivisionError, "division by zero"):
            api.swa_halo_attention(*case.args(), scale=scale)
    for scale in (1e39, -1e39, 1e-39, -1e-39):
        with expect_error(OverflowError, "too large to pack"):
            api.swa_halo_attention(*case.args(), scale=scale)


def test_replay_changed_chunks(mesh_device):
    """Four checked replays change q, kv, slot, start and end without changing the input buffers."""
    regression.test_trace_replay_follows_staged_chunks(mesh_device)


def test_scale_is_in_the_program_key(mesh_device):
    """The compute kernel receives scale and its reciprocal at compile time."""
    case = golden.Case(mesh_device, seed=83, slot=0, start=0, end=5120)
    ttnn.synchronize_device(mesh_device)
    mesh_device.clear_program_cache()
    mesh_device.enable_program_cache()
    entries = []
    for scale in (golden.SCALE, golden.SCALE * 0.75, golden.SCALE):
        before = case.ring()
        expected = golden.R.reference(
            case.q,
            case.kv,
            *before,
            case.sink,
            slot=case.slot,
            start=case.start,
            end=case.end,
            scale=scale,
            **golden.HEADS,
        )
        out = api.swa_halo_attention(*case.args(), scale=scale)
        entries.append(mesh_device.num_program_cache_entries())
        golden.check_call(out, case, before, expected, mesh_device=mesh_device, tolerance=TOL)
        ttnn.deallocate(out)
    if getattr(api.swa_halo_attention, "is_cpp_operation", False):
        assert 0 < entries[0] < entries[1] == entries[2]
