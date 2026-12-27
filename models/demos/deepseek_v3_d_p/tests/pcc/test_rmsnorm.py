# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
PCC test for distributed RMSNorm.

Compares distributed RMSNorm (rms_norm_pre_all_gather + all_gather + rms_norm_post_all_gather)
against PyTorch reference implementation.

Tests that hidden dimension sharding across chips produces correct results when
using the distributed RMSNorm approach with all-gather for global statistics.
"""


import os

import pytest
import torch
from loguru import logger
from tracy import signpost

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    torus_x_device_params,
    torus_xy_device_params,
    torus_y_device_params,
)
from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import flash_stage_mesh
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology
from models.demos.deepseek_v3_d_p.tt.tt_distributed_rms_norm import TtDistributedRmsNorm
from models.demos.deepseek_v3_d_p.utils.chunk_config import PREFILL_CHUNK_TOKENS_PER_CHIP
from tt_py_test_utils_common.utils_for_testing import assert_with_pcc


def _ci_unsupported_param_combos(**params):
    on_ci = params["is_ci_env"] or params["is_ci_v2_env"]
    isl_per_chip = params["isl_per_chip"]

    if not on_ci:
        return False
    if isl_per_chip == 4096:
        return True
    return False


@pytest.mark.uncollect_if(pred=_ci_unsupported_param_combos)
@pytest.mark.parametrize(
    "isl_per_chip, emb_dim, epsilon, num_links",
    [(PREFILL_CHUNK_TOKENS_PER_CHIP, 7168, 1e-6, 1)],
    ids=["isl_5k"],
)
@pytest.mark.parametrize(
    "mesh_device, device_params, tp_axis",
    [
        pytest.param(
            (1, 4),
            torus_x_device_params(),
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 4), topology="ring"),
            id="torus-x-1x4",
        ),
        # LoudBox 8-chip ring.
        pytest.param(
            (1, 8),
            torus_x_device_params(),
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 8), topology="ring"),
            id="torus-x-1x8",
        ),
        # One 4x4 prefill stage (a Galaxy tray half): TP=4 on the axis-1 ring.
        pytest.param(
            (4, 4),
            torus_x_device_params(),
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
        pytest.param(
            (4, 4),
            torus_xy_device_params(),
            1,
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id="torus-xy-4x4",
        ),
    ],
    indirect=["mesh_device", "device_params"],
)
def test_rmsnorm_distributed(mesh_device, device_params, tp_axis, isl_per_chip, emb_dim, epsilon, num_links):
    """
    Test distributed RMSNorm against PyTorch reference.

    Input tensor is sharded across 4 chips along embedding dimension.
    Each chip computes local statistics, then all-gather combines them
    for global normalization.

    Configuration:
    - Input shape: (1, 1, isl_per_chip, 7168) - 4D format
    - Per device: (1, 1, isl_per_chip, 1792) - 7168 / 4 = 1792
    - Stats gathered along cluster_axis=tp_axis
    """
    torch.manual_seed(42)

    num_devices = mesh_device.get_num_devices()
    mesh_shape = mesh_device.shape
    per_device_width = emb_dim // mesh_shape[tp_axis]

    # 4D shapes for distributed RMSNorm
    inp_shape_full = (1, 1, isl_per_chip, emb_dim)
    inp_shape_per_device = (1, 1, isl_per_chip, per_device_width)

    logger.debug(f"Testing with mesh_shape={mesh_shape}, num_devices={num_devices}")
    logger.debug(f"Full input: {inp_shape_full}, per-device: {inp_shape_per_device}")

    topology = per_axis_topology(device_params["fabric_config"])[tp_axis]
    logger.debug(f"Using topology: {topology}")

    signpost(f"RMSNorm PCC test - {mesh_shape=} {isl_per_chip=} {emb_dim=} {num_links=} {topology=}")

    # Create random input tensor
    torch_input = torch.randn(inp_shape_full, dtype=torch.bfloat16).float()
    logger.debug(f"Created torch input: {torch_input.shape}")

    # Create PyTorch RMSNorm reference with random weights
    rmsnorm = torch.nn.RMSNorm(emb_dim, eps=epsilon)
    rmsnorm.weight.data.uniform_(-1, 1)
    logger.debug(f"Created torch.nn.RMSNorm with weight: {rmsnorm.weight.shape}")

    # Compute PyTorch reference
    logger.debug("Computing PyTorch reference output")
    torch_reference = rmsnorm(torch_input)
    logger.debug(f"PyTorch reference output shape: {torch_reference.shape}")

    # ============================================
    # Distributed RMSNorm using TtDistributedRmsNorm module
    # ============================================
    logger.debug("Running distributed RMSNorm (tensor sharded across chips)")

    # Initialize TtDistributedRmsNorm module
    distributed_rmsnorm = TtDistributedRmsNorm(
        mesh_device=mesh_device,
        emb_dim=emb_dim,
        epsilon=epsilon,
        torch_weight=rmsnorm.weight,
        cluster_axis=tp_axis,
        num_links=num_links,
        topology=topology,
    )

    # Shard input across devices along width dimension (dim=3) over the TP axis
    tt_input_sharded = ttnn.from_torch(
        torch_input,
        mesh_mapper=ttnn.ShardTensor2dMesh(
            mesh_device, mesh_shape=mesh_shape, dims=(None, 3) if tp_axis == 1 else (3, None)
        ),
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        dtype=ttnn.bfloat16,
    )
    logger.debug(f"Created sharded input: {tt_input_sharded.shape}")

    # Run distributed RMSNorm forward pass
    tt_output_distributed = distributed_rmsnorm(tt_input_sharded)
    logger.debug(f"Distributed output shape (sharded): {tt_output_distributed.shape}")

    # Convert distributed output to torch (concat shards along dim 3)
    tt_distributed_torch = ttnn.to_torch(
        tt_output_distributed,
        mesh_composer=ttnn.ConcatMesh2dToTensor(
            mesh_device, mesh_shape=mesh_shape, dims=(0, 3) if tp_axis == 1 else (3, 0)
        ),
    )
    logger.debug(f"Distributed output (concatenated) shape: {tt_distributed_torch.shape}")

    # ============================================
    # Compare output against PyTorch reference
    # ============================================
    logger.debug("Comparing distributed RMSNorm vs PyTorch reference")
    # The 2x4 Fabric2D profile replicates the TP-sharded tensor across the two SP rows. The composer
    # concatenates those replicas on dim 0, so validate every replica against the same reference.
    torch_reference = torch_reference.expand(mesh_shape[1 - tp_axis], -1, -1, -1)
    pcc_passed, pcc_message = assert_with_pcc(
        torch_reference.to(torch.float32),
        tt_distributed_torch.to(torch.float32),
        pcc=0.99,
    )
    logger.debug(f"Distributed vs PyTorch: {pcc_message}")
    assert pcc_passed, f"Distributed RMSNorm PCC test failed: {pcc_message}"

    logger.debug("PCC test passed!")


@pytest.mark.uncollect_if(pred=_ci_unsupported_param_combos)
@pytest.mark.parametrize("isl_per_chip, emb_dim, epsilon", [(640, 4096, 1e-6)], ids=["640"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 1),
            torus_y_device_params(fabric_payload_size=7 * 1024),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 1), topology="ring"),
            id="torus-y-8x1",
        ),
    ],
    indirect=True,
)
def test_rmsnorm_tp1(mesh_device, device_params, isl_per_chip, emb_dim, epsilon):
    """
    Regression: the module must survive a cluster axis of length 1.

    ``ttnn.all_gather`` aborts at ``num_devices == 1`` rather than degenerating to a copy, so before
    the TP=1 guard this module died on any single-column mesh. Runs on LoudBox as a native ``(8,1)``
    mesh -- the same single-column shape a PP=4 x TP=1 x SP=8 galaxy stage uses -- so it needs no
    galaxy time. A bare ``(1,1)`` mesh is not feasible on this hardware and would only skip.
    """
    torch.manual_seed(42)

    sm = mesh_device
    mesh_shape = sm.shape
    assert mesh_shape[1] == 1, f"expected a single-column mesh, got {tuple(mesh_shape)}"

    torch_input = torch.randn((1, 1, isl_per_chip, emb_dim), dtype=torch.bfloat16).float()
    rmsnorm = torch.nn.RMSNorm(emb_dim, eps=epsilon)
    rmsnorm.weight.data.uniform_(-1, 1)
    torch_reference = rmsnorm(torch_input).expand(mesh_shape[0], -1, -1, -1)

    signpost(f"RMSNorm PCC test - TP=1 {tuple(mesh_shape)=} {isl_per_chip=} {emb_dim=}")

    norm = TtDistributedRmsNorm(
        mesh_device=sm,
        emb_dim=emb_dim,
        epsilon=epsilon,
        torch_weight=rmsnorm.weight,
        cluster_axis=1,
        num_links=1,
        topology=ttnn.Topology.Linear,
    )
    tt_input = ttnn.from_torch(
        torch_input,
        mesh_mapper=ttnn.ShardTensor2dMesh(sm, mesh_shape=mesh_shape, dims=(None, 3)),
        layout=ttnn.TILE_LAYOUT,
        device=sm,
        dtype=ttnn.bfloat16,
    )
    tt_output = ttnn.to_torch(
        norm(tt_input), mesh_composer=ttnn.ConcatMesh2dToTensor(sm, mesh_shape=mesh_shape, dims=(0, 3))
    )

    pcc_passed, pcc_message = assert_with_pcc(torch_reference.to(torch.float32), tt_output.to(torch.float32), pcc=0.99)
    assert pcc_passed, f"TP=1 RMSNorm PCC test failed: {pcc_message}"


@pytest.mark.uncollect_if(pred=_ci_unsupported_param_combos)
@pytest.mark.parametrize(
    "isl_per_chip, emb_dim, epsilon", [(PREFILL_CHUNK_TOKENS_PER_CHIP, 7168, 1e-6)], ids=["isl_5k"]
)
def test_rmsnorm_single_chip(device, isl_per_chip, emb_dim, epsilon):
    """
    Test single-chip full dimension RMSNorm against PyTorch reference.

    Input tensor runs on a single device with full embedding dimension.

    Configuration:
    - Input shape: (1, 1, isl_per_chip, emb_dim) - 4D format
    - Full embedding dimension on single chip
    """
    torch.manual_seed(42)

    inp_shape = (1, 1, isl_per_chip, emb_dim)

    logger.debug(f"Testing single-chip RMSNorm with shape={inp_shape}")
    signpost(f"RMSNorm PCC test - single-chip {isl_per_chip=} {emb_dim=}")

    # Create random input tensor
    torch_input = torch.randn(inp_shape, dtype=torch.bfloat16).float()
    logger.debug(f"Created torch input: {torch_input.shape}")

    # Create PyTorch RMSNorm reference with random weights
    rmsnorm = torch.nn.RMSNorm(emb_dim, eps=epsilon)
    rmsnorm.weight.data.uniform_(-1, 1)
    logger.debug(f"Created torch.nn.RMSNorm with weight: {rmsnorm.weight.shape}")

    # Compute PyTorch reference
    torch_reference = rmsnorm(torch_input)
    logger.debug(f"PyTorch reference output shape: {torch_reference.shape}")

    # Convert input to TT tensor
    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        dtype=ttnn.bfloat16,
    )

    # Convert weight to TT tensor
    tt_weight = ttnn.from_torch(
        rmsnorm.weight.unsqueeze(0).unsqueeze(0).unsqueeze(0),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        dtype=ttnn.bfloat16,
    )

    # Run single-chip RMSNorm
    tt_output = ttnn.rms_norm(tt_input, weight=tt_weight, epsilon=epsilon)
    logger.debug(f"TT output shape: {tt_output.shape}")

    # Convert output to torch
    tt_output_torch = ttnn.to_torch(tt_output)
    logger.debug(f"TT output (torch) shape: {tt_output_torch.shape}")

    # Compare output against PyTorch reference
    logger.debug("Comparing single-chip RMSNorm vs PyTorch reference")
    pcc_passed, pcc_message = assert_with_pcc(
        torch_reference.to(torch.float32),
        tt_output_torch.to(torch.float32),
        pcc=0.99,
    )
    logger.debug(f"Single-chip vs PyTorch: {pcc_message}")
    assert pcc_passed, f"Single-chip RMSNorm PCC test failed: {pcc_message}"

    logger.debug("PCC test passed!")


@flash_stage_mesh(trace_region_size=16 << 20)
@pytest.mark.parametrize("capacity", [1, 4])
def test_flash_wide_norm_staging(mesh_device, device_params, capacity):
    """Compare direct L1 reads and the packed shortcut trace with two independent DRAM reads."""
    from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK
    from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.wide import TtWideRead
    from tt_py_test_utils_common.measure.trace import TracedStep

    mesh = mesh_device
    gen = torch.Generator().manual_seed(23)
    logits, gamma = torch.randn(3, generator=gen), torch.randn(5632, generator=gen)
    rows = CHUNK // mesh.shape[0]
    limit = rows * capacity if capacity > 1 else None
    reader = TtWideRead(mesh, logits, gamma, 1e-5, row_capacity=limit)
    fixed = TtWideRead(mesh, logits, gamma, 1e-5) if limit else reader
    shortcut = TtWideRead(
        mesh, torch.randn(3, generator=gen), torch.randn(5632, generator=gen), 1e-5, row_capacity=limit
    )
    heights = (4, 1, 3, 2) if limit else (1,)
    # F4 varies the live height on each chip. F1 also checks a distinct input on each SP row.
    length, dims = (rows, (None, 3)) if limit else (CHUNK, (2, 3))
    inputs = [
        chunk_to_device(mesh, torch.randn(1, 3, n * length, 5632, generator=gen).bfloat16(), dims) for n in heights
    ]

    def dram_read(r, x):
        mixture = r.mix(x)
        assert mixture.memory_config() == ttnn.L1_MEMORY_CONFIG
        return r._normalize_shard(ttnn.to_memory_config(mixture, ttnn.DRAM_MEMORY_CONFIG))

    def reads():
        return [out for x in inputs for out in (reader(x), *reader.read_with_shortcut(x, shortcut))]

    expected = []
    for x in inputs:
        target = dram_read(fixed, x)
        expected.extend((target, target, dram_read(shortcut, x)))

    def compare(outputs):
        for actual, reference in zip(outputs, expected, strict=True):
            assert actual.memory_config() == ttnn.DRAM_MEMORY_CONFIG
            assert actual.shape == reference.shape and actual.dtype == reference.dtype == ttnn.bfloat16
            if not os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
                for a, b in zip(ttnn.get_device_tensors(actual), ttnn.get_device_tensors(reference), strict=True):
                    torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(b), rtol=0, atol=0)

    compare(reads())
    programs = mesh.num_program_cache_entries()
    with TracedStep(mesh, reads, compile_runs=0) as trace:
        trace.capture()
        assert mesh.num_program_cache_entries() == programs
        for _ in range(10):
            trace.replay(sync=False)
        ttnn.synchronize_device(mesh)
        compare(trace.output)
