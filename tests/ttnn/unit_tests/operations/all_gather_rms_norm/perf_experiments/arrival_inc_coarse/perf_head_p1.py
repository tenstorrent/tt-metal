# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""HEAD vs HEAD+p1 by the eval/ccl_perf protocol (mirror of ../../perf_focus_measure.py), every variant and shape in
ONE session on the same 1 x 4 mesh. Not a test_*.py file: it runs only when named.

AGRMS_BENCH_SHAPES = comma list of MxW[Ln] per-chip shapes (Ln: num_links override; default the focus case's 2).
Per shape the order of the two variants alternates (base, p1 / p1, base / ...).
AGRMS_BENCH_ABLATE = an AGRMS_ABLATE list for both variants (e.g. "xport" = payload stubbed, or
"stats_c,stats_rd,norm_c,norm_dm" = transport alone); ablated runs skip the correctness check and the dispatch check.

    CCL_PERF_OUT=<dir> AGRMS_BENCH_SHAPES=640x1408,128x1408 scripts/run_safe_pytest.sh --no-precompile <this file> -s
"""

import os
import sys

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import ttnn  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _head_p1 import load  # noqa: E402

from eval.golden_tests.all_gather_rms_norm.feature_spec import LOOSE_CASES  # noqa: E402
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm  # noqa: E402
from ttnn.operations.all_gather_rms_norm import INPUT_TAGGERS, all_gather_rms_norm  # noqa: E402

head_p1 = load()
OUT = Path(os.environ.get("CCL_PERF_OUT", "generated/agrms_perf/head_p1"))
EXPERIMENTS = int(os.environ.get("CCL_PERF_EXPERIMENTS", str(ccl_perf.CHECK_EXPERIMENTS)))
SHAPES = os.environ.get("AGRMS_BENCH_SHAPES", "640x1408").split(",")
CASE = next(c for c in LOOSE_CASES if c.get("extras", {}).get("perf_focus"))


def _router():
    cfg = ttnn.FabricRouterConfig()
    cfg.max_packet_payload_size_bytes = 14 * 1024 + 64
    return cfg


@pytest.mark.timeout(7200)
@pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
            "fabric_router_config": _router(),
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
            "trace_region_size": ccl_perf.TRACE_REGION_SIZE,
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_perf_head_p1(mesh_device):
    ablate = os.environ.get("AGRMS_BENCH_ABLATE", "")
    if ablate:
        os.environ["AGRMS_ABLATE"] = ablate
    else:
        os.environ.pop("AGRMS_ABLATE", None)
    suffix = "_abl_" + ablate.replace(",", "-") if ablate else ""
    for si, spec in enumerate(SHAPES):
        shape, _, links = spec.partition("L")
        m, w = (int(v) for v in shape.split("x"))
        axes = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}
        if links:
            axes["num_links"] = int(links)
        inputs = ((1, 1, m, w),)
        for name, tagger in INPUT_TAGGERS.items():
            axes[name] = tagger(inputs, axes)
        extras = CASE["extras"]
        variants = [("base", all_gather_rms_norm), ("p1", head_p1.all_gather_rms_norm)]
        if si % 2:
            variants.reverse()
        for vname, op in variants:
            call, check = prepare_all_gather_rms_norm(
                inputs, mesh_device=mesh_device, extras=extras, op=op, epsilon=1e-5, **axes
            )
            if not ablate:
                check(call())  # every measured variant is correct first
            tag = f"{m}x{w}_L{axes['num_links']}_{vname}{suffix}"
            ccl_perf.run(
                mesh_device,
                call,
                experiments=EXPERIMENTS,
                out_path=OUT / f"{tag}.json",
                label=tag,
                meta={"op": "all_gather_rms_norm", "variant": vname, "ablate": ablate, "experiments": EXPERIMENTS},
                dispatch=not ablate,
            )
            print(f"BENCH {tag}: written {OUT / (tag + '.json')}")
    os.environ.pop("AGRMS_ABLATE", None)
