# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Measure steady dispatch with the original golden inputs, including the first in-place ring update."""

import pytest
import torch
import ttnn

from eval.golden_tests.swa_halo_attention import helpers as golden
from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.test_regression import PCC
from ttnn.operations import swa_halo_attention as api


def validator(case):
    # Host packing and the in-kernel conversion to BF8 can differ by a quantization step.
    # The first call reads the golden random ring. Every repeat reads the validated device ring.
    before = case.ring()
    expected = case.expected(before)
    updated = None
    repeated = None

    def validate(out):
        nonlocal updated, repeated, expected
        if updated is None:
            golden.check_call(out, case, before, expected, mesh_device=case.mesh, tolerance=PCC)
            updated = [[t.clone() for t in shards] for shards in case.ring()]
            expected = None
            return

        for label, previous, actual in zip(("key", "value"), updated, case.ring(), strict=True):
            for chip, (a, b) in enumerate(zip(previous, actual, strict=True)):
                assert torch.equal(a, b), f"repeated call changed the {label} ring on chip {chip}"
        if repeated is None:
            golden.check_call(out, case, updated, case.expected(updated), mesh_device=case.mesh, tolerance=PCC)
            repeated = [t.clone() for t in golden.read_back(out)]
            return
        for chip, (a, b) in enumerate(zip(repeated, golden.read_back(out), strict=True)):
            assert torch.equal(a, b), f"steady repeat changed the output on chip {chip}"

    return validate


@pytest.mark.parametrize(
    "mesh_device,device_params,case_id",
    [
        pytest.param(
            (2, 2), {"fabric_config": ttnn.FabricConfig.FABRIC_2D, "trace_region_size": 8 << 20}, "steady", id="steady"
        )
    ],
    indirect=["mesh_device", "device_params"],
)
def test_host_perf(mesh_device, case_id):
    import intree_host_comparison as hc

    calls = {}

    def bind(case, phase, block):
        if phase not in calls:
            inputs = golden.Case(mesh_device, seed=21 if phase == "address" else 11, **GOLDEN_CHUNK)
            kwargs = {}
            if phase == "held":
                kwargs["output_tensor"] = ttnn.allocate_tensor_on_device(
                    ttnn.Shape([1, 1, 2560, 2048]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device
                )
            calls[phase] = hc.BoundCall(api.swa_halo_attention, validator(inputs), inputs.args(), kwargs)
        return calls[phase]

    adapter = hc.RouteAdapter("native", bind)
    result = hc.NativeBenchmark(adapter, hc.BenchmarkRuntime.from_ttnn(mesh_device)).run(case_id, case_id)
    result.write_json(hc.evidence_path(case_id))
