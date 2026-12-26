# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""A/B of the l1_resident_rows copy against the real op, same session, same 1x4 mesh, eval/ccl_perf protocol.

    AB_ORDER=base,cand CCL_PERF_OUT=<dir> scripts/run_safe_pytest.sh --no-precompile <this file> -s
Variants: base = real op; cand = copy (resident rows); AB_SHAPE=MxW overrides the per-chip shape (domain sweep).
"""
import os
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

cand_op = load().all_gather_rms_norm
EXPERIMENTS = int(os.environ.get("CCL_PERF_EXPERIMENTS", str(ccl_perf.CHECK_EXPERIMENTS)))
OUT = Path(os.environ.get("CCL_PERF_OUT", "generated/agrms_perf/l1_resident_rows"))
ORDER = os.environ.get("AB_ORDER", "base,cand").split(",")
# copy variants: env set while the descriptor is built (the copy reads them per call)
VARIANT_ENV = {
    "cand": {},  # resident rows + colocated stats cores (the candidate)
    "first": {"AGRMS_STATS_PLACE": "first"},  # resident rows, stats cores = first workers (as the op)
    "colostream": {"AGRMS_L1ROW": "0"},  # streaming (DRAM re-read), colocated stats cores
    "bwdskip": {"AGRMS_PROBE_SKIP_BWD_READ": "1"},  # probe: cand without the bwd ports' DRAM reads (wrong output)
    "stream": {"AGRMS_L1ROW": "0", "AGRMS_STATS_PLACE": "first"},  # copy == op
}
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
    print("inputs", inputs)
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    extras = CASE["extras"]
    for v in ORDER:
        op = base_op if v == "base" else cand_op
        env = VARIANT_ENV.get(v, {})
        os.environ.update(env)
        call, check = prepare_all_gather_rms_norm(
            inputs, mesh_device=mesh_device, extras=extras, op=op, epsilon=1e-5, **axes
        )
        out = call()
        if v != "bwdskip":
            check(out)
        else:  # the probe must really drop the reads: its output is wrong
            try:
                check(out)
                print("PROBE bwdskip: output still correct -> probe NOT active")
            except Exception as e:  # noqa: BLE001
                print(f"PROBE bwdskip: output wrong as expected ({type(e).__name__})")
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
        for k in env:
            os.environ.pop(k, None)
