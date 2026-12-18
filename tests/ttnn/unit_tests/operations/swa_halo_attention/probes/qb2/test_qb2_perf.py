# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Repeat-safe steady-state dispatch. The ordinary golden suite also uses unrelated old and new rings."""

import pytest
import torch
import ttnn

from eval.golden_tests.swa_halo_attention import helpers as golden
from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.test_regression import PCC
from ttnn.operations import swa_halo_attention as api


def steady_inputs(mesh_device, seed):
    """Initialize the prior slot to the final 128 rows. The op reads and writes the ring on every call."""
    case = golden.Case(mesh_device, seed=seed, **GOLDEN_CHUNK)
    assert case.start == 5120 and case.end == 10240 and case.slot == 1
    keys, values = case.ring()
    for chip, (k, v) in enumerate(zip(keys, values, strict=True)):
        # For a complete unwrapped chunk the last rows belong to SP row one.
        tail = case.kv[2 + chip % 2][0, :, -128:, :]
        k[case.slot] = tail[..., :192]
        v[case.slot] = tail[..., 192:]
    for name, tensors, width in [("key_ring", keys, 192), ("value_ring", values, 128)]:
        host = golden._host([t.bfloat16() for t in tensors], ttnn.bfloat8_b, mesh_device)
        setattr(case, name, host.to(mesh_device, golden.served_memory_config(mesh_device, width)))
    return case


def read_all(out, case):
    return [ttnn.to_torch(shard) for t in (out, case.key_ring, case.value_ring) for shard in ttnn.get_device_tensors(t)]


def validator(case):
    before = case.ring()
    expected = case.expected(before)
    checked = []

    def validate(out):
        if not checked:
            golden.check_call(out, case, before, expected, mesh_device=case.mesh, tolerance=PCC)
            # Keep an independent host copy of every output and both slots on all four chips.
            checked.extend(t.clone() for t in read_all(out, case))
            assert len(checked) == 12
        else:
            for a, b in zip(checked, read_all(out, case), strict=True):
                assert torch.equal(a, b), "repeated call changed validated attention output or ring"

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
            inputs = steady_inputs(mesh_device, 21 if phase == "address" else 11)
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
