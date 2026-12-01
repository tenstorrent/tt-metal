# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of groupnorm_sc_N_1_HW_C_b: native C++ op versus the frozen generic_op route."""

import json
import os

import pytest
import torch
import ttnn
import intree_host_comparison as hc
import groupnorm_sc_N_1_HW_C_b_generic  # frozen generic route, provided by the driver
from ttnn.operations import groupnorm_sc_N_1_HW_C_b as op_pkg

from tests.ttnn.unit_tests.operations.groupnorm_sc_N_1_HW_C_b.pre_migration._gn_common import (
    RM,
    TILE,
    Case,
    affine_to_device,
    check_contract,
    input_memory_config,
    reference,
    torch_inputs,
)

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

# Out of place only: the harness's steady state repeats one bound call, which in place would normalize its own output.
CASES = [
    # The smallest supported input (the golden suite's smallest): one tile, one group, no optional argument.
    pytest.param(Case((1, 1, 32, 32), 1, affine="no_affine"), id="dram_min_32x32_g1"),
    # cg20_rm_tilized_on_device: DRAM ROW_MAJOR, gamma + beta, enough data for device time to matter.
    pytest.param(Case((1, 1, 1024, 640), 32, layout=RM), id="dram_rm_1024x640_g32"),
    # The golden suite's largest L1 interleaved input, its optional arguments set: an L1 output, gamma only, eps.
    pytest.param(
        Case((1, 1, 4096, 320), 32, placement="L1", out_l1=True, affine="gamma_only", eps=1e-6),
        id="l1_4096x320_l1_out_gamma_only",
    ),
    # bs_tile_even_1024x1280_8x8: block sharded on the 8x8 grid, out of place.
    pytest.param(Case((1, 1, 1024, 1280), 32, layout=TILE, placement=(8, 8)), id="bs_tile_1024x1280_8x8"),
]


@pytest.mark.parametrize("case", CASES)
def test_host_perf(device, case, request):
    torch.manual_seed(0)
    x, gamma, beta = torch_inputs(case)
    expected = reference(x, case.num_groups, gamma, beta, case.eps)
    mem = input_memory_config(case, device)

    def make_input():
        return ttnn.from_torch(x, dtype=case.dtype, layout=case.layout, device=device, memory_config=mem)

    def make_kwargs():
        kwargs = {}
        if gamma is not None:
            kwargs["gamma"] = affine_to_device(gamma, case, device)
        if beta is not None:
            kwargs["beta"] = affine_to_device(beta, case, device)
        if case.eps != 1e-5:
            kwargs["eps"] = case.eps
        if case.out_l1:
            kwargs["memory_config"] = ttnn.L1_MEMORY_CONFIG
        return kwargs

    def validate(out):
        check_contract(out, case=case, mem=mem, expected=expected)

    def route(name, op):
        return hc.RouteAdapter(
            name,
            lambda case_, phase, block: hc.BoundCall(op, validate, (make_input(), case.num_groups), make_kwargs()),
        )

    native = lambda *a, **k: op_pkg.groupnorm_sc_N_1_HW_C_b(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", groupnorm_sc_N_1_HW_C_b_generic.groupnorm_sc_N_1_HW_C_b),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
