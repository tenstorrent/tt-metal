# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""A/B of the landing_order copy against the real op: same session, same 1x4 mesh, eval/ccl_perf protocol.

    AB_ORDER=base,lag4,lag4t8 CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile <this file> -s
Variants: base = the real op; lag<L>[t<T>] = the copy with AGRLO_LAG=L (0 = gates off) and AGRLO_TAIL=T (only the
last T rows of a port gated; absent = every row). AB_SHAPE=MxW overrides the per-chip shape, AB_LINKS the links.
"""
import os
import re
import sys

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import ttnn  # noqa: E402

from eval.golden_tests.all_gather_rms_norm.feature_spec import LOOSE_CASES  # noqa: E402
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm  # noqa: E402
from ttnn.operations.all_gather_rms_norm import INPUT_TAGGERS, all_gather_rms_norm as base_op  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _load import load  # noqa: E402
from _load_min import load as load_min  # noqa: E402

cand_op = load().all_gather_rms_norm
min_op = load_min().all_gather_rms_norm
EXPERIMENTS = int(os.environ.get("CCL_PERF_EXPERIMENTS", str(ccl_perf.CHECK_EXPERIMENTS)))
OUT = Path(os.environ.get("CCL_PERF_OUT", "generated/agrms_perf/landing_order"))
ORDER = os.environ.get("AB_ORDER", "base,lag4").split(",")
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
def test_ab(mesh_device):
    axes = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}
    inputs = CASE["inputs"]
    tag = "focus"
    if os.environ.get("AB_SHAPE"):
        m, w = (int(v) for v in os.environ["AB_SHAPE"].split("x"))
        inputs = [tuple(list(inputs[0][:-2]) + [m, w])] + list(inputs[1:])
        tag = f"{m}x{w}"
    if os.environ.get("AB_LINKS"):
        axes["num_links"] = int(os.environ["AB_LINKS"])
        tag += f"_L{axes['num_links']}"
    print("inputs", inputs, "axes", axes)
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    extras = CASE["extras"]
    for v in ORDER:
        if v == "base":
            op = base_op
        elif v == "min":  # the minimal graduation copy (fixed lag 4, gates E_p p>=2 and W_p p>=3)
            op = min_op
        else:
            mt = re.fullmatch(r"lag(\d+)(?:t(\d+))?(?:c(\d+))?(?:w(\d+))?(?:e(\d+))?(nw)?", v)
            assert mt, v
            os.environ["AGRLO_LAG"] = mt.group(1)
            os.environ["AGRLO_TAIL"] = mt.group(2) or "0"
            os.environ["AGRLO_CAP"] = mt.group(3) or "0"
            os.environ["AGRLO_WMIN"] = mt.group(4) or "3"
            os.environ["AGRLO_EMIN"] = mt.group(5) or "2"
            os.environ["AGRLO_NOWAIT"] = "1" if mt.group(6) else "0"
            op = cand_op
        call, check = prepare_all_gather_rms_norm(
            inputs, mesh_device=mesh_device, extras=extras, op=op, epsilon=1e-5, **axes
        )
        check(call())
        label = f"{tag}_{v}"
        ccl_perf.run(
            mesh_device,
            call,
            experiments=EXPERIMENTS,
            out_path=OUT / f"{label}.json",
            label=label,
            meta={"variant": v, "inputs": str(inputs)},
            dispatch=True,
        )
