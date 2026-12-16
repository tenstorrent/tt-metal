# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Dense matmul over the tensor prefetcher with no program config.

``PREFETCH_WITH_EXPERIMENTAL_MATMUL=1`` is the e2e switch. The call goes to
``ttnn.experimental.quasar.matmul`` without a program config, which is what selects the Quasar
unified matmul, and the prefetcher pipes' two receivers are its cores. Two receivers fit on a
three-cluster device.
"""

import pytest
import torch

import ttnn
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size
from models.experimental.ops.quasar.tests.gpt_oss_ops import graph_case as G


@pytest.fixture
def prefetch_cleanup():
    yield
    prefetch.stop()


def _require_two_node_prefetcher(device):
    if not ttnn.experimental.is_tensor_prefetcher_supported(device):
        pytest.skip("tensor prefetcher is not available on this device")
    grid = get_compute_grid_size(device)
    if grid.x < 2 and grid.y < 2:
        pytest.skip(f"prefetch needs two compute nodes; grid is {grid.x}x{grid.y}")


def _pcc(got, expected) -> float:
    got = got.float().reshape(-1)
    expected = expected.float().reshape(-1)
    got = got - got.mean()
    expected = expected - expected.mean()
    denom = torch.linalg.vector_norm(got) * torch.linalg.vector_norm(expected)
    if float(denom) == 0.0:
        return 1.0 if torch.allclose(got, expected) else 0.0
    return float(torch.dot(got, expected) / denom)


@G.with_default_mesh()
def test_experimental_matmul_prefetch_no_program_config(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """A rank-2 weight, the attention/lm_head shape, prefetched onto two nodes."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    torch.manual_seed(2)
    m, k, n = 32, 64, 128
    pt_act = torch.randn(1, 1, m, k)
    pt_weight = torch.randn(k, n)
    activation = ttnn.from_torch(
        pt_act,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    weight = ttnn.from_torch(
        pt_weight,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output = prefetch.experimental_matmul(
        activation, weight, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(output).float().reshape(m, n)
    expected = pt_act[0, 0].float() @ pt_weight.float()
    assert _pcc(got, expected) > 0.99


@G.with_default_mesh()
@pytest.mark.parametrize("m", [32, 128], ids=["decode_m32", "prefill_m128"])
def test_experimental_linear_prefetch_bias(ttnn_mesh_device, monkeypatch, prefetch_cleanup, m):
    """``experimental_linear`` with a bias, the router shape, at a decode and a prefill row count."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    torch.manual_seed(5)
    k, n = 64, 128
    pt_act = torch.randn(1, 1, m, k)
    pt_weight = torch.randn(k, n)
    pt_bias = torch.randn(1, n)

    def to_device(t):
        return ttnn.from_torch(
            t,
            device=ttnn_mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    output = prefetch.experimental_linear(
        to_device(pt_act),
        to_device(pt_weight),
        bias=to_device(pt_bias),
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    got = ttnn.to_torch(output).float().reshape(m, n)
    expected = pt_act[0, 0].float() @ pt_weight.float() + pt_bias.float()
    assert _pcc(got, expected) > 0.99


@G.with_default_mesh()
def test_experimental_matmul_prefetch_unsupported_width_falls_back(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """A weight whose N cannot split over two nodes stays on the ordinary op and still matches."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    torch.manual_seed(6)
    m, k, n = 32, 64, 32
    pt_act = torch.randn(1, 1, m, k)
    pt_weight = torch.randn(k, n)

    def to_device(t):
        return ttnn.from_torch(
            t,
            device=ttnn_mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    output = prefetch.experimental_matmul(
        to_device(pt_act), to_device(pt_weight), dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(output).float().reshape(m, n)
    assert _pcc(got, pt_act[0, 0].float() @ pt_weight.float()) > 0.99


@G.with_default_mesh()
def test_experimental_matmul_prefetch_row_chunks(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """A tall activation whose output slice would not fit runs in row chunks that are joined."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_EXPERIMENTAL_MATMUL", "1")
    monkeypatch.setattr(prefetch, "_dense_chunk_tiles", lambda *args: 1)
    torch.manual_seed(6)
    m, k, n = 96, 64, 128
    pt_act = torch.randn(1, 1, m, k)
    pt_weight = torch.randn(k, n)

    def to_device(t):
        return ttnn.from_torch(
            t,
            device=ttnn_mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    output = prefetch.experimental_matmul(
        to_device(pt_act), to_device(pt_weight), dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(output).float().reshape(m, n)
    assert _pcc(got, pt_act[0, 0].float() @ pt_weight.float()) > 0.99
