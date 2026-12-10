# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Ring-mock cells (eval/golden_tests/matmul_reduce_scatter/test_ring_mock.py) on the transport_link_rate COPY
(mrs/), golden-checked. Variant via TT_TLR_* env. Run with --import-mode=prepend and -k <cell>."""

import os
from pathlib import Path

from eval.golden_tests._ccl import perf_measure  # noqa: F401 — sets the profiler env before any mesh opens
from eval import ccl_perf
import pytest

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter
from eval.golden_tests.matmul_reduce_scatter.test_ring_mock import _cases
from eval.golden_tests.matmul_reduce_scatter.topology import fabric_config_for
import importlib, os as _os

matmul_reduce_scatter = importlib.import_module(
    "ttnn.operations.matmul_reduce_scatter.perf_experiments.transport_link_rate." + _os.environ.get("TLR_PKG", "mrs")
).matmul_reduce_scatter

_fabric_mesh_cache = mesh_fixtures.fabric_mesh_cache
mesh_device = mesh_fixtures.mesh_device_fixture(fabric_config_for)


@pytest.mark.parametrize("mesh_shape,fabric_config,inputs,axes", _cases())
def test_tlr_mock(mesh_shape, fabric_config, inputs, axes, mesh_device):
    assert tuple(mesh_device.shape) == tuple(mesh_shape)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=mesh_device, op=matmul_reduce_scatter, **axes)
    check(call())
    check(call())  # second call: the persistent semaphores / mailboxes re-armed


def _perf_cases():
    want = os.environ.get("TLR_MOCK_ID", "")  # substrings, '&'-joined, all must appear in the case id
    return [c for c in _cases() if all(w in c.id for w in want.split("&"))]


@pytest.mark.parametrize("mesh_shape,fabric_config,inputs,axes", _perf_cases())
def test_tlr_mock_perf(mesh_shape, fabric_config, inputs, axes, _fabric_mesh_cache):
    """eval/ccl_perf protocol on one ring-mock cell (golden check first). Out: results/<TLR_LABEL>/mock.json."""
    mesh = _fabric_mesh_cache.get(fabric_config, mesh_shape, trace_region_size=ccl_perf.TRACE_REGION_SIZE)
    call, check = prepare_matmul_reduce_scatter(inputs, mesh_device=mesh, op=matmul_reduce_scatter, **axes)
    check(call())
    out = (
        Path(__file__).parent
        / "results"
        / os.environ.get("TLR_LABEL", "mock")
        / f"mock_{mesh_shape[0]}x{mesh_shape[1]}.json"
    )
    ccl_perf.run(
        mesh,
        call,
        experiments=int(os.environ.get("CCL_PERF_EXPERIMENTS", "5")),
        out_path=out,
        label=os.environ.get("TLR_LABEL", "mock"),
        meta={},
        dispatch=False,
    )
