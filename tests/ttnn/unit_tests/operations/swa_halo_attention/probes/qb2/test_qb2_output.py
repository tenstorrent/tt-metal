# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Caller-held output validation and in-place safety on the reduced mesh."""

import os

import pytest
import torch
import ttnn

from eval.golden_tests.swa_halo_attention import helpers as golden
from eval.golden_tests.swa_halo_attention import test_regression as regression
from ttnn.operations import swa_halo_attention as api

pytestmark = pytest.mark.parametrize(
    "mesh_device,device_params",
    [pytest.param((2, 2), {"fabric_config": ttnn.FabricConfig.FABRIC_2D, "trace_region_size": 8 << 20}, id="qb2")],
    indirect=True,
)

native_only = pytest.mark.skipif(os.environ.get("TT_PRE_MIGRATION_MODE") != "native", reason="native output parameter")


def blank(mesh, *, width=2048, dtype=ttnn.bfloat16, memory=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 2560, width]), dtype, ttnn.TILE_LAYOUT, mesh, memory)


def test_default_output(mesh_device):
    case = golden.Case(mesh_device, seed=43, slot=0, start=0, end=5120)
    before = case.ring()
    expected = case.expected(before)
    out = api.swa_halo_attention(*case.args())
    golden.check_call(out, case, before, expected, mesh_device=mesh_device, tolerance=regression.PCC)


@native_only
def test_live_outputs_and_hits(mesh_device):
    a = golden.Case(mesh_device, seed=61, slot=0, start=0, end=5120)
    b = golden.Case(mesh_device, seed=62, slot=1, start=0, end=5120)
    x, y = blank(mesh_device), blank(mesh_device)
    assert x.buffer_address() != y.buffer_address()
    ttnn.synchronize_device(mesh_device)
    mesh_device.clear_program_cache()
    mesh_device.enable_program_cache()
    saved = None
    for i, (case, buffer) in enumerate(((a, x), (b, y), (a, x))):
        before = case.ring()
        expected = case.expected(before)
        out = api.swa_halo_attention(*case.args(), output_tensor=buffer)
        assert out.buffer_address() == buffer.buffer_address()
        if i == 0:
            entries = mesh_device.num_program_cache_entries()
            assert entries > 0
        else:
            assert mesh_device.num_program_cache_entries() == entries
        golden.check_call(out, case, before, expected, mesh_device=mesh_device, tolerance=regression.PCC)
        if saved is None:
            saved = golden.read_back(x)
        else:
            assert all(torch.equal(t, u) for t, u in zip(saved, golden.read_back(x), strict=True))


@native_only
def test_query_needs_a_device(mesh_device, expect_error):
    """The public mesh checks run before the framework sees the input tensors."""
    case = golden.Case(mesh_device, seed=68, slot=0, start=0, end=5120)
    shape = case.q_tt.shape
    host = ttnn.from_torch(torch.zeros(tuple(shape), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
    released = ttnn.allocate_tensor_on_device(
        shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    ttnn.deallocate(released)
    for invalid in (host, released):
        before = ttnn._ttnn.get_device_operation_id()
        with expect_error((RuntimeError, ValueError), "allocated device tensor"):
            api.swa_halo_attention(invalid, *case.args()[1:])
        assert ttnn._ttnn.get_device_operation_id() == before


@native_only
def test_wrong_output(mesh_device, expect_error):
    case = golden.Case(mesh_device, seed=63, slot=0, start=0, end=5120)
    for wrong in (
        blank(mesh_device, width=2016),
        blank(mesh_device, dtype=ttnn.float32),
        blank(mesh_device, memory=ttnn.L1_MEMORY_CONFIG),
        case.q_tt,
    ):
        with expect_error((RuntimeError, ValueError), "output_tensor"):
            api.swa_halo_attention(*case.args(), output_tensor=wrong)
    out = api.swa_halo_attention(*case.args(), output_tensor=None)
    assert out.buffer_address() != case.q_tt.buffer_address()


@native_only
def test_held_output_replay(mesh_device):
    case = golden.Case(mesh_device, seed=72, slot=0, start=0, end=5120)
    held = blank(mesh_device)
    api.swa_halo_attention(*case.args(), output_tensor=held)
    tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    try:
        try:
            out = api.swa_halo_attention(*case.args(), output_tensor=held)
        finally:
            ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
        assert out.buffer_address() == held.buffer_address()
        for slot, start, end in [(1, 0, 5120), (1, 5120, 9000), (0, 1280, 6400)]:
            case.stage(slot=slot, start=start, end=end)
            before = case.ring()
            expected = case.expected(before)
            # A normal call has to leave the trace's scratch, output and semaphore bindings valid.
            other = golden.Case(mesh_device, seed=end, slot=0, start=0, end=5120)
            live = api.swa_halo_attention(*other.args())
            assert live.buffer_address() != held.buffer_address()
            ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=True)
            golden.check_call(held, case, before, expected, mesh_device=mesh_device, tolerance=regression.PCC)
    finally:
        ttnn.release_trace(mesh_device, tid)


@native_only
def test_program_resource_lifetime(mesh_device):
    """With a caller-owned output, cache eviction must release private scratch and semaphore storage."""
    case = golden.Case(mesh_device, seed=78, slot=0, start=0, end=5120)
    held = blank(mesh_device)

    def allocated():
        ttnn.synchronize_device(mesh_device)
        return {
            kind: ttnn.get_memory_view(mesh_device, kind).total_bytes_allocated_per_bank
            for kind in (ttnn.BufferType.DRAM, ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
        }

    mesh_device.clear_program_cache()
    mesh_device.enable_program_cache()
    before = allocated()
    for _ in range(2):
        api.swa_halo_attention(*case.args(), output_tensor=held)
        peak = allocated()
        for _ in range(8):
            api.swa_halo_attention(*case.args(), output_tensor=held)
        assert allocated() == peak
        mesh_device.clear_program_cache()
        assert allocated() == before
