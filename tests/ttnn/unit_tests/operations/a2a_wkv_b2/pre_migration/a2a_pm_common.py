# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Shared inputs, independent reference and output checks for the a2a_wkv_b2 pre-migration suite.

The reference is the golden suite's own (eval/golden_tests/a2a_wkv_b2/helpers.py): pure torch, fp64,
one ring at a time, built from the bfloat8_b W values the device holds. The mesh and fabric come from the
golden feature spec (A2A_MESH / A2A_FABRIC overrides honoured), so this suite runs where the golden suite runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch
import ttnn

from eval.golden_tests.a2a_wkv_b2 import feature_spec as fs
from eval.golden_tests.a2a_wkv_b2.helpers import (
    TOLERANCES,
    Tolerance,
    check_mesh_output,
    expected_outputs,
)

MESH_SHAPE = fs.MESH_SHAPE
FABRIC_CONFIG = fs.FABRIC_CONFIG
CLUSTER_AXIS = fs.CLUSTER_AXIS
NUM_LINKS = 2  # the op's default and the only value its contract accepts on a 4-chip ring
ATTN_SHAPE, W_SHAPE = fs.INPUTS[0]
RING = MESH_SHAPE[CLUSTER_AXIS]
OUT_SHAPE = [1, ATTN_SHAPE[1] // RING, ATTN_SHAPE[2] * RING, W_SHAPE[-1]]
PCC = TOLERANCES[(ttnn.bfloat8_b, False)]
WEIGHT_SCALE = 0.05  # golden helpers: keeps |out| ~ 1 for unit-variance attn over K = 512

# PCC is blind to a uniform scale error. The precision baseline measured the median got/true ratio at
# ~1.013 (HiFi2 16-bit DEST + bfloat8_b pack bias) and gates |median - 1| < 0.03; the least-squares
# slope below is the same quantity in a cheaper form, under the same bound.
SCALE_BOUND = 0.03

MESH_PARAMS = [
    pytest.mark.parametrize("device_params", [{"fabric_config": FABRIC_CONFIG}], indirect=True),
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
]
TRACE_MESH_PARAMS = [
    pytest.mark.parametrize(
        "device_params", [{"fabric_config": FABRIC_CONFIG, "trace_region_size": 1 << 20}], indirect=True
    ),
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
]


def compute_config(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=False):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=math_fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
    )


def to_mesh_per_chip(chips, mesh_device, *, dtype, layout, memory_config):
    shards = [ttnn.from_torch(t, dtype=dtype, layout=layout) for t in chips]
    return ttnn.from_host_shards(shards, mesh_device.shape).to(mesh_device, memory_config)


def to_mesh_replicated(t, mesh_device, *, dtype, layout, memory_config):
    return ttnn.from_torch(
        t,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def host_attn(mesh_device, seed, *, shape=ATTN_SHAPE, scale=1.0):
    """One distinct bf16 attn per chip (a misrouted block cannot pass)."""
    g = torch.Generator().manual_seed(1000 + seed)
    return [
        (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16)
        for _ in range(mesh_device.get_num_devices())
    ]


def host_weight(seed, *, shape=W_SHAPE):
    g = torch.Generator().manual_seed(2000 + seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * WEIGHT_SCALE).to(torch.bfloat16)


@dataclass
class Case:
    chips: list
    w: torch.Tensor
    attn_tt: ttnn.Tensor
    w_tt: ttnn.Tensor
    w_dev: torch.Tensor  # W as chip 0 holds it, read back before any op call (bfloat8_b-quantized)
    _expected: list = field(default=None, repr=False)

    def expected(self, mesh_device):
        if self._expected is None:
            self._expected = expected_outputs(mesh_device, self.chips, self.w_dev, cluster_axis=CLUSTER_AXIS)
        return self._expected


def make_case(
    mesh_device,
    seed,
    *,
    scale=1.0,
    attn_shape=ATTN_SHAPE,
    w_shape=W_SHAPE,
    attn_dtype=ttnn.bfloat16,
    attn_layout=ttnn.ROW_MAJOR_LAYOUT,
    attn_mem=ttnn.DRAM_MEMORY_CONFIG,
    w_dtype=ttnn.bfloat8_b,
    w_layout=ttnn.TILE_LAYOUT,
    w_mem=ttnn.DRAM_MEMORY_CONFIG,
):
    chips = host_attn(mesh_device, seed, shape=attn_shape, scale=scale)
    w = host_weight(seed, shape=w_shape)
    attn_tt = to_mesh_per_chip(chips, mesh_device, dtype=attn_dtype, layout=attn_layout, memory_config=attn_mem)
    w_tt = to_mesh_replicated(w, mesh_device, dtype=w_dtype, layout=w_layout, memory_config=w_mem)
    w_dev = ttnn.to_torch(ttnn.get_device_tensors(w_tt)[0]) if w_layout == ttnn.TILE_LAYOUT else w
    return Case(chips, w, attn_tt, w_tt, w_dev)


def read_back(t):
    return [ttnn.to_torch(x).to(torch.float32) for x in ttnn.get_device_tensors(t)]


def addresses(t):
    return tuple(x.buffer_address() for x in ttnn.get_device_tensors(t))


def check_output(out, case, mesh_device):
    """Golden contract + accuracy check on every chip, plus a scale check PCC cannot do."""
    expected = case.expected(mesh_device)
    check_mesh_output(
        out,
        expected,
        mesh_device=mesh_device,
        shape=OUT_SHAPE,
        tolerance=Tolerance(pcc=PCC),
        tokens_per_chip=ATTN_SHAPE[2],
        cluster_axis=CLUSTER_AXIS,
    )
    assert out.storage_type() == ttnn.StorageType.DEVICE
    actual = read_back(out)
    assert len(actual) == mesh_device.get_num_devices()
    a = torch.stack(actual).to(torch.float64).flatten()
    e = torch.stack(expected).to(torch.float64).flatten()
    slope = float((a @ e) / (e @ e))
    assert abs(slope - 1.0) < SCALE_BOUND, f"output/reference scale {slope:.4f} (uniform scale error?)"
    return actual


def assert_inputs_untouched(case):
    """attn and W must read back exactly as written (the op must not write its inputs)."""
    for i, (got, want) in enumerate(zip(read_back(case.attn_tt), case.chips)):
        assert torch.equal(got, want.to(torch.float32)), f"chip {i}: attn modified by the op"
    for i, got in enumerate(read_back(case.w_tt)):
        assert torch.equal(got, case.w_dev.to(torch.float32)), f"chip {i}: W modified by the op"
