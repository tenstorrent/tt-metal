# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""arrival_inc_coarse A/B by the eval/ccl_perf protocol, every variant in ONE session on the same 1 x 4 mesh.

AGRMS_BENCH_PLAN = comma list of variant labels, run in that order:
    base        the real op, unchanged
    r<N>        the copy, one landing increment per N rows per link (a trailing "b" marks a repeat)
    p<N>        r<N> with packed scatter packets (run_pages tiles, up to 4 in-bank pieces, straddling rows)
    nf          the copy at R=1 with UNFLUSHED increments (diagnostic upper bound only, not correct)
  each optionally suffixed with "@xport": transport alone (AGRMS_ABLATE=stats_c,stats_rd,norm_c,norm_dm).
AGRMS_BENCH_SHAPE = H,W per chip (default the focus 640,1408); AGRMS_BENCH_LINKS (default 2).

    CCL_PERF_OUT=<dir> AGRMS_BENCH_PLAN=base,r2,r4 scripts/run_safe_pytest.sh --no-precompile <this file> -s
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
from _coarse import load  # noqa: E402

from eval.golden_tests.all_gather_rms_norm.feature_spec import LOOSE_CASES  # noqa: E402
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm  # noqa: E402
from ttnn.operations.all_gather_rms_norm import INPUT_TAGGERS, all_gather_rms_norm  # noqa: E402

coarse = load()
OUT = Path(os.environ.get("CCL_PERF_OUT", "generated/agrms_perf/arrival_inc_coarse"))
PLAN = os.environ.get("AGRMS_BENCH_PLAN", "base,r2,r4,r1,nf,base2").split(",")
CASE = next(c for c in LOOSE_CASES if c.get("extras", {}).get("perf_focus"))
XPORT = "stats_c,stats_rd,norm_c,norm_dm"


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
def test_perf_coarse(mesh_device):
    axes = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}
    inputs = list(CASE["inputs"])
    if os.environ.get("AGRMS_BENCH_SHAPE"):
        h, w = (int(v) for v in os.environ["AGRMS_BENCH_SHAPE"].split(","))
        inputs[0] = (1, 1, h, w)
    if os.environ.get("AGRMS_BENCH_LINKS"):
        axes["num_links"] = int(os.environ["AGRMS_BENCH_LINKS"])
    if os.environ.get("AGRMS_BENCH_DTYPE"):
        axes["dtype"] = getattr(ttnn, os.environ["AGRMS_BENCH_DTYPE"])
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    extras = CASE["extras"]
    shape_tag = "x".join(map(str, inputs[0])) + f"_L{axes['num_links']}_{str(axes['dtype']).split('.')[-1]}"
    for label in PLAN:
        name, _, mode = label.partition("@")
        env = {
            "AGRMS_ABLATE": XPORT if mode == "xport" else "",
            "AGRMS_INC_NOFLUSH": "",
            "AGRMS_INC_ROWS": "",
            "AGRMS_PACK": "0",
        }
        if name.startswith("base"):
            op = all_gather_rms_norm
        elif name == "nf":
            op, env["AGRMS_INC_NOFLUSH"], env["AGRMS_INC_ROWS"] = coarse.all_gather_rms_norm, "1", "1"
        elif name.startswith("p"):  # packed scatter packets, R = digits
            op, env["AGRMS_INC_ROWS"], env["AGRMS_PACK"] = coarse.all_gather_rms_norm, name[1:].rstrip("b"), "1"
        else:
            op, env["AGRMS_INC_ROWS"] = coarse.all_gather_rms_norm, name[1:].rstrip("b")
        for k, v in env.items():
            if v:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)
        call, check = prepare_all_gather_rms_norm(
            inputs, mesh_device=mesh_device, extras=extras, op=op, epsilon=1e-5, **axes
        )
        if mode != "xport":
            check(call())  # every measured full-op variant is correct first
        tag = f"{shape_tag}_{label.replace('@', '_')}"
        res = ccl_perf.run(
            mesh_device,
            call,
            experiments=ccl_perf.CHECK_EXPERIMENTS,
            out_path=OUT / f"{tag}.json",
            label=tag,
            meta={"op": "all_gather_rms_norm", "variant": label, "env": env},
            dispatch=mode != "xport",
        )
        print(f"BENCH {tag}: written {OUT / (tag + '.json')}")
    for k in ("AGRMS_ABLATE", "AGRMS_INC_NOFLUSH", "AGRMS_INC_ROWS", "AGRMS_PACK"):
        os.environ.pop(k, None)
