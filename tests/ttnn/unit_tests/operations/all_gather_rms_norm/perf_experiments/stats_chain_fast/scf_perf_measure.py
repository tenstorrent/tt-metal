# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device time of the perf-focus LOOSE_CASE by the eval/ccl_perf.py protocol, on an explicitly opened 1 x 4 mesh.

The golden suite's eval/golden_tests/all_gather_rms_norm/perf_measure.py resolves the case's pinned (1, 4) mesh from
the system mesh descriptor, which this box reports as 4 x 1 (the same four chips and links, along axis 0), so it
collects no case here. This file measures the same case (same prepare(), same ccl_perf.run(), same production fabric
router payload) on a mesh opened as 1 x 4 directly. Not a test_*.py file: it runs only when named.

    CCL_PERF_EXPERIMENTS=5 CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile \\
        tests/ttnn/unit_tests/operations/all_gather_rms_norm/perf_focus_measure.py -s
"""

import os

from eval import ccl_perf

for _k, _v in ccl_perf.PROFILER_ENV.items():
    os.environ.setdefault(_k, _v)

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import ttnn  # noqa: E402

from eval.golden_tests.all_gather_rms_norm.feature_spec import LOOSE_CASES  # noqa: E402
from eval.golden_tests.all_gather_rms_norm.helpers import prepare_all_gather_rms_norm  # noqa: E402
import os as _os, sys as _sys  # noqa: E402

_sys.path.insert(0, _os.path.dirname(__file__))
from _scf_load import load  # noqa: E402

_m = load()
INPUT_TAGGERS, all_gather_rms_norm = _m.INPUT_TAGGERS, _m.all_gather_rms_norm

EXPERIMENTS = int(os.environ.get("CCL_PERF_EXPERIMENTS", str(ccl_perf.CHECK_EXPERIMENTS)))
OUT = Path(os.environ.get("CCL_PERF_OUT", "generated/agrms_perf/latest"))
QUICK = os.environ.get("CCL_PERF_QUICK") == "1"
CASE = dict(next(c for c in LOOSE_CASES if c.get("extras", {}).get("perf_focus")))
# domain sweep overrides (stats_chain_fast): AGRMS_SCF_SHAPE="M,W_local", AGRMS_SCF_DTYPE=float32
if os.environ.get("AGRMS_SCF_SHAPE"):
    _m, _w = (int(v) for v in os.environ["AGRMS_SCF_SHAPE"].split(","))
    CASE["inputs"] = ((1, 1, _m, _w),)
if os.environ.get("AGRMS_SCF_DTYPE") == "float32":
    CASE["dtype"] = ttnn.float32
    CASE["gamma_dtype"] = ttnn.float32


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
def test_perf_focus(mesh_device):
    axes = {k: v for k, v in CASE.items() if k not in ("inputs", "extras")}
    inputs = CASE["inputs"]
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    extras = CASE["extras"]
    call, check = prepare_all_gather_rms_norm(
        inputs, mesh_device=mesh_device, extras=extras, op=all_gather_rms_norm, epsilon=1e-5, **axes
    )
    if not QUICK:
        check(call())
    label = os.environ.get("CCL_PERF_LABEL", "perf_focus_1x1x640x1408")
    meta = {
        "op": "all_gather_rms_norm",
        "case": label,
        "focus": True,
        **{k: v for k, v in extras.items() if k.startswith("sol_")},
        "experiments": EXPERIMENTS,
    }
    ccl_perf.run(
        mesh_device,
        call,
        experiments=EXPERIMENTS,
        out_path=OUT / f"{label}.json",
        label=label,
        meta=meta,
        dispatch=not QUICK,
    )
