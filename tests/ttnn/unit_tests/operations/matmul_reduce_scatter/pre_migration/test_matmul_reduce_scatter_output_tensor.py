# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Preallocated output_tensor contract tests for native matmul_reduce_scatter."""

import importlib
import os
import re

import pytest
import torch
import ttnn

from eval.golden_tests._ccl import mesh_fixtures
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor

SOURCE_ENTRY = "ttnn.operations.matmul_reduce_scatter:matmul_reduce_scatter"


@pytest.fixture(scope="module", name="_fabric_mesh_cache")
def _module_fabric_mesh_cache():
    cache = mesh_fixtures.FabricMeshCache()
    yield cache
    cache.close()


@pytest.fixture
def mesh_1x4(_fabric_mesh_cache):
    return _fabric_mesh_cache.get(
        ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
        mesh_shape=(1, 4),
        trace_region_size=16 << 20,
    )


def _op():
    module, _, name = (os.environ.get("TT_PRE_MIGRATION_ENTRY") or SOURCE_ENTRY).partition(":")
    return getattr(importlib.import_module(module), name)


DEVICE_FIXTURE = "mesh_1x4"


def inputs(mesh):
    rows, cols = tuple(mesh.shape)
    for seed, a_shape, w_shape, topo, sd in (
        (1, (1, 1, 256, 256), (256, 512), ttnn.Topology.Ring, -1),
        (2, (1, 1, 512, 512), (512, 512), ttnn.Topology.Linear, -2),
        # Input A matches output shape (1, 1, 256, 128) so in-place refusal is exercised!
        (3, (1, 1, 256, 128), (128, 512), ttnn.Topology.Ring, -1),
    ):
        torch.manual_seed(seed)
        a = torch.randn((rows, cols, *a_shape), dtype=torch.float32).to(torch.bfloat16)
        w = (torch.randn((rows, cols, *w_shape), dtype=torch.float32) * (w_shape[0] ** -0.5)).to(torch.bfloat16)
        ta = create_ttnn_input_tensor(a, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        tw = create_ttnn_input_tensor(w, mesh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        yield (ta, tw), {"cluster_axis": 1, "scatter_dim": sd, "topology": topo, "num_links": 2}


@pytest.fixture
def op_device(request):
    return request.getfixturevalue(DEVICE_FIXTURE)


def _outs(result):
    return list(result) if isinstance(result, (list, tuple)) else [result]


def _host(t):
    return [ttnn.to_torch(part) for part in ttnn.get_device_tensors(t)]


def _blank_like(t, shape=None, dtype=None, memory_config=None):
    host = torch.zeros(list(shape or t.shape), dtype=torch.float32)
    mapper = ttnn.ReplicateTensorToMesh(t.device())
    return ttnn.from_torch(
        host,
        dtype=dtype or t.dtype,
        layout=t.layout,
        device=t.device(),
        memory_config=memory_config or t.memory_config(),
        mesh_mapper=mapper,
    )


def _same(a, b):
    ha, hb = _host(a), _host(b)
    return len(ha) == len(hb) and all(torch.equal(x, y) for x, y in zip(ha, hb))


def _same_spec(a, b):
    return (
        list(a.shape) == list(b.shape)
        and a.dtype == b.dtype
        and a.layout == b.layout
        and a.memory_config() == b.memory_config()
    )


def test_none_allocates_as_before(op_device):
    op = _op()
    for args, kwargs in inputs(op_device):
        expected = op(*args, **kwargs)
        got = op(*args, **{**kwargs, "output_tensor": None})
        assert _same(got, expected)


def test_the_given_output_is_written_and_returned(op_device):
    op = _op()
    for args, kwargs in inputs(op_device):
        expected = op(*args, **kwargs)
        out = _blank_like(expected)
        got = op(*args, **{**kwargs, "output_tensor": out})
        assert got.buffer_address() == out.buffer_address()
        assert _same(got, expected)


def test_fresh_outputs_hit_the_program_cache(op_device):
    op = _op()
    for args, kwargs in inputs(op_device):
        expected = op(*args, **kwargs)
        prev = _blank_like(expected)
        first = op(*args, **{**kwargs, "output_tensor": prev})
        before = op_device.num_program_cache_entries()
        fresh = _blank_like(expected)
        got = op(*args, **{**kwargs, "output_tensor": fresh})
        assert before > 0 and op_device.num_program_cache_entries() == before
        assert first.buffer_address() == prev.buffer_address() != fresh.buffer_address()
        assert got.buffer_address() == fresh.buffer_address()
        assert _same(got, expected)


def test_an_output_of_another_spec_is_refused(op_device, expect_error):
    op = _op()
    for args, kwargs in inputs(op_device):
        expected = op(*args, **kwargs)
        wider = [*list(expected.shape)[:-1], list(expected.shape)[-1] + 32]
        wrong_specs = [
            _blank_like(expected, shape=wider),
            _blank_like(expected, memory_config=ttnn.L1_MEMORY_CONFIG),
            _blank_like(expected, dtype=ttnn.float32),
        ]
        for wrong in wrong_specs:
            try:
                assert not _same_spec(expected, wrong)
                op_device.clear_program_cache()
                op_device.enable_program_cache()
                for warmed in (False, True):
                    if warmed:
                        op(*args, **kwargs)
                    with expect_error(RuntimeError, "output_tensor"):
                        op(*args, **{**kwargs, "output_tensor": wrong})
            finally:
                ttnn.deallocate(wrong)
        break


def test_in_place_is_refused(op_device, expect_error):
    op = _op()
    checked = 0
    for args, kwargs in inputs(op_device):
        expected = op(*args, **kwargs)
        for arg in args:
            if _same_spec(arg, expected):
                checked += 1
                with expect_error(RuntimeError, "output_tensor"):
                    op(*args, **{**kwargs, "output_tensor": arg})
    assert checked >= 1
