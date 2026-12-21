# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host cold/hot timing of ds41_kv_compressor: native C++ op versus the frozen generic_op route."""
import json
import os

import pytest
import ttnn
import intree_host_comparison as hc
import ds41_kv_compressor_generic  # frozen generic route, provided by the driver
from ttnn.operations import ds41_kv_compressor as op_pkg

import pm_kvc_reference as ref

BLOCKS = int(os.environ.get("BENCH_BLOCKS", "20"))
EPS = 1e-6

HIFI4 = dict(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)

# (rows, ratio, valid, make_host kwargs, compute config kwargs or None), from the acceptance suite's cases
CASES = [
    pytest.param(256, 2, 128, {}, None, id="r2_256_full"),
    pytest.param(1024, 2, 512, {"kv_scale": 30.0}, None, id="r2_1024_full"),
    pytest.param(512, 1, 256, {}, HIFI4, id="r1_512_partial_hifi4"),
]


@pytest.mark.parametrize(("rows", "ratio", "valid", "make_kw", "cfg"), CASES)
def test_host_perf(device, rows, ratio, valid, make_kw, cfg, request):
    host = ref.make_host(rows, ratio, seed=rows * 10 + ratio, **make_kw)

    def kwargs():
        kw = {"valid": valid, "eps": EPS}
        if cfg is not None:
            kw["compute_kernel_config"] = ttnn.ComputeConfigDescriptor(**cfg)
        return kw

    def make_input():
        return ref.to_device(host, device)

    def validate(out):
        latent_t, records_t = out
        ref.check_outputs(latent_t, records_t, host, ratio, valid, EPS)

    def route(name, op):
        return hc.RouteAdapter(name, lambda case, phase, block: hc.BoundCall(op, validate, make_input(), kwargs()))

    native = lambda *a, **k: op_pkg.ds41_kv_compressor(*a, **k)  # noqa: E731
    case_id = request.node.callspec.id
    result = hc.HostComparison(
        route("generic", ds41_kv_compressor_generic.ds41_kv_compressor),
        route("native", native),
        hc.BenchmarkRuntime.from_ttnn(device),
    ).run(case_id, None, blocks=BLOCKS)
    out = hc.evidence_path(case_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.as_dict(), indent=1, sort_keys=True))
