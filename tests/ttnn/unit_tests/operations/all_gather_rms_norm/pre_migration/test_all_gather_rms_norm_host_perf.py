# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of all_gather_rms_norm: native C++ op versus the frozen generic_op route.

The mesh is the suite's fabric mesh (conftest.agrn_mesh: FABRIC_2D_TORUS_XY, production payload) for a Ring along
cluster_axis 1. Inputs, weights and the reference follow the acceptance suite (agrn_pm_lib / the golden helpers).
"""

import json
import os

import all_gather_rms_norm_generic  # frozen generic route, provided by the driver
import intree_host_comparison as hc
import pytest
import ttnn
from ttnn.operations import all_gather_rms_norm as op_pkg

import agrn_pm_lib as lib
from agrn_pm_lib import HS, TL, Case

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))

CASES = [
    # smallest supported input: one row per device (decode)
    pytest.param(Case((1, 1, 1, 384)), id="decode_1x384"),
    # device time matters: the q_a latent PERF FOCUS call
    pytest.param(Case((1, 1, 640, 384)), id="qa_640x384"),
    # sharded: HEIGHT_SHARDED input consumed in place, sharded output
    pytest.param(Case((1, 1, 640, 384), mem=HS, out="sharded"), id="height_sharded_640x384"),
    # every optional argument set: LayerNorm + gamma + beta (TILE), HiFi2, 16-bit DEST, the indexer-k model call
    pytest.param(
        Case(
            (1, 1, 640, 32), norm="layer_norm", gamma=TL, beta=True, fp32_dest=False, fidelity=ttnn.MathFidelity.HiFi2
        ),
        id="indexer_ln_640x32",
    ),
]


@pytest.mark.parametrize("case", CASES)
def test_host_perf(agrn_mesh, case, request):
    mesh = agrn_mesh(case.topology, case.cluster_axis)
    ref = lib.build(mesh, case, seed=0)  # torch inputs, weights and the expected output, built once

    def make_call_args():
        # every input built again from its torch tensor: each cache hit runs on new buffers
        b = lib.build(mesh, case, x=ref.x, gamma=ref.gamma, beta=ref.beta)
        return (b.tx,), dict(b.kwargs)

    def validate(out):
        lib.check(out, ref, mesh=mesh)

    def route(name, op):
        def bind(_case, _phase, _block):
            args, kwargs = make_call_args()
            return hc.BoundCall(op, validate, args, kwargs)

        return hc.RouteAdapter(name, bind)

    native = lambda *a, **k: op_pkg.all_gather_rms_norm(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", all_gather_rms_norm_generic.all_gather_rms_norm),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(mesh),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
