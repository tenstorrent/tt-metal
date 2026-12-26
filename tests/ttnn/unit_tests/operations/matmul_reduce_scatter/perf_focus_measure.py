# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device time of matmul_reduce_scatter's model cases by the eval/ccl_perf.py protocol, on an explicitly opened (1, 4)
FABRIC_2D mesh (the golden harness's loose-case collection selects nothing on this box's 4x1 system mesh).

Not collected by default (no test_ prefix in the file name); run as

    MRS_PERF_OUT=<dir> MRS_PERF_CASES=1792,640 MRS_PERF_OUT_DTYPE=float32 CCL_PERF_EXPERIMENTS=5 \\
        scripts/run_safe_pytest.sh --no-precompile tests/ttnn/unit_tests/operations/matmul_reduce_scatter/perf_focus_measure.py -s

Each case is checked bit-exact against stock (fp32) / its typecast (bf16) before it is timed.

MRS_VARIANT=<path.py>: a Python file executed (runpy) before the first call, to measure a variant without touching
the op — e.g. set knobs on the program-descriptor module (`pd.MM_LEAD = 0`) or point `pd.KERNEL_DIR` at a copy of
the kernels. It receives `pd` (the program-descriptor module) in its globals.
"""

import os
from pathlib import Path

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

import pytest  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device  # noqa: E402
from eval.golden_tests._ccl.mesh_fixtures import FabricMeshCache  # noqa: E402

OUT = Path(os.environ.get("MRS_PERF_OUT", "generated/solo_perf/latest"))
EXPERIMENTS = int(os.environ.get("CCL_PERF_EXPERIMENTS", str(ccl_perf.CHECK_EXPERIMENTS)))
CASES = [int(k) for k in os.environ.get("MRS_PERF_CASES", "1792,640").split(",")]
OUT_DTYPE = {"float32": ttnn.float32, "bfloat16": ttnn.bfloat16}[os.environ.get("MRS_PERF_OUT_DTYPE", "float32")]
CHECK = os.environ.get("MRS_PERF_CHECK", "1") == "1"
HIFI4 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


@pytest.fixture(scope="module")
def perf_mesh():
    cache = FabricMeshCache()
    yield cache.get(ttnn.FabricConfig.FABRIC_2D, (1, 4), trace_region_size=ccl_perf.TRACE_REGION_SIZE)
    cache.close()


@pytest.mark.timeout(7200)
@pytest.mark.parametrize("K", CASES)
def test_perf_focus(perf_mesh, K):
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter
    from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter_program_descriptor as pd

    if os.environ.get("MRS_VARIANT"):
        import runpy

        runpy.run_path(os.environ["MRS_VARIANT"], init_globals={"pd": pd})
        import sys

        sys.modules["ttnn.operations.matmul_reduce_scatter.matmul_reduce_scatter"]._DESC_CACHE.clear()

    m = perf_mesh
    rows, cols = tuple(m.shape)
    torch.manual_seed(0)
    a = torch.randn((rows, cols, 1, 1, 640, K)).to(torch.bfloat16)
    w = quantize_like_device((torch.randn((rows, cols, K, 5632)) * K**-0.5).to(torch.bfloat16), ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a, m, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, m, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)

    def call():
        return matmul_reduce_scatter(
            ta,
            tw,
            cluster_axis=1,
            scatter_dim=-1,
            topology=ttnn.Topology.Linear,
            num_links=2,
            compute_kernel_config=HIFI4,
            output_dtype=OUT_DTYPE,
        )

    if CHECK:
        cfg = ttnn.init_device_compute_kernel_config(
            m.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        )
        ref = ttnn.reduce_scatter(
            ttnn.linear(ta, tw, dtype=ttnn.float32, compute_kernel_config=cfg),
            dim=3,
            cluster_axis=1,
            topology=ttnn.Topology.Linear,
        )
        if OUT_DTYPE == ttnn.bfloat16:
            ref = ttnn.typecast(ref, ttnn.bfloat16)
        got = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(call())]
        want = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ref)]
        for i, (g, r) in enumerate(zip(got, want)):
            assert torch.equal(g, r), f"device {i}: {(g != r).sum().item()} elements differ from stock"
    ccl_perf.run(
        m,
        call,
        experiments=EXPERIMENTS,
        out_path=OUT / f"m5f_K{K}_{str(OUT_DTYPE).split('.')[-1]}.json",
        label=f"m5f K={K}",
        meta={"op": "matmul_reduce_scatter", "case": f"m5f_K{K}"},
    )
