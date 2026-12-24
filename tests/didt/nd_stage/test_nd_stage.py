# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""ND stage gate: two probes on every core of every chip, each checked on the core itself.

  MM_L1ACC      unpack -> SrcA/B, FPU matmul with K=256 per block, partials summed by packer L1 accumulation
                (the production spill path)
  UNPACK_PACK   int32 tiles cycled L1 -> DEST -> L1, no arithmetic

The target is a Blackhole Galaxy: each probe runs alone on all 32 chips at once, on the full worker grid of each
(12x10 = 120 cores). Every core compares its output with its own iteration 0. Iteration 0 is also compared across
all cores and chips, and for UNPACK_PACK against the exact golden, which catches a core that is stably wrong.

The verdict for each failing (device, core) is the set of stages every failing probe exercises minus the stages a
passing probe clears. Fails MM_L1ACC only -> unpackers into SrcA/B, FPU MVMUL, packer L1 accumulation. Fails
UNPACK_PACK only -> unpacker into DEST. Fails both -> DEST, packer. L1 stays a suspect in every case: the probes
touch only their CBs. Each ND record also carries a per-bit flip histogram and the face columns hit.

Wall time is ~ 2 x ND_PROBE_SECONDS plus compile and calibration.

Env:
  ND_PROBE_SECONDS  seconds per probe (default 20)
  ND_LAUNCHES       program launches per probe (default 1). The probe's iterations are split evenly, so the
                    running time stays ND_PROBE_SECONDS while kernel load, go and done happen that many times.
                    Every launch is checked. For a core that fails when a kernel starts, not while it runs
  ND_REPORT_DIR     where the JSON report goes (default generated/nd_stage)
  ND_INJECT         positive control, PROBE@x,y[@iter]: flip one output bit of that probe on that core (every
                    device). The test then passes only if exactly that core and probe are flagged. iter 0
                    exercises the consensus path
  ND_INJECT_FAIL    1: report the ND_INJECT flip as a real failure, to exercise whatever consumes a failing run

The didt runner runs this test as its nd:stage step (tests/didt/runner_configs). The run ends with the "Chip map" /
"ND report" / "ND summary" lines the other didt tests print, one check per program launch, so the runner
attributes a failure to devices and cores the same way.
"""

import json
import os
import socket
import time
from pathlib import Path

import pytest
from loguru import logger

from models.common.utility_functions import skip_for_wormhole_b0
from tests.didt.nd_stage import nd_stage_lib as nd


def _calibrate(runner, seconds):
    """Iterations per probe for `seconds` of running, measured on the full grid."""
    iters, rates = {}, {}
    for p in nd.PROBES:
        iters[p], rates[p] = runner.calibrate(p, seconds)
        logger.info(f"calibrate {p:12s} {rates[p]:12.1f} it/s -> {iters[p]} iters")
    return iters, rates


def _fmt_core(v, identity):
    line = f"dev {v['device']:2d} core ({v['core'][0]},{v['core'][1]}): FAIL {nd.signature(v)}"
    if loc := nd.where(identity, v["device"]):
        line += f" | {loc}"
    return line


@skip_for_wormhole_b0("The probes target the Blackhole matmul di/dt fault")
@pytest.mark.parametrize("mesh_device", [pytest.param((8, 4), id="galaxy")], indirect=["mesh_device"])
def test_nd_stage(mesh_device):
    grid = mesh_device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    seconds = nd.env_seconds()
    launches = int(os.environ.get("ND_LAUNCHES", "1"))
    assert launches >= 1, f"ND_LAUNCHES={launches} must be at least 1"
    inject = nd.parse_inject(os.environ.get("ND_INJECT"))
    if inject:
        assert inject.core[0] < gx and inject.core[1] < gy, f"ND_INJECT core {inject.core} outside the {gx}x{gy} grid"
    runner = nd.Runner(mesh_device, gx, gy, inject=inject)
    device_ids = list(mesh_device.get_device_ids())
    identity = nd.device_identity(device_ids)
    logger.info(
        f"nd_stage: {len(device_ids)} devices, grid {gx}x{gy}, {len(nd.PROBES)} probes x {seconds:.0f} s, "
        f"{launches} launches per probe"
    )

    t0 = time.perf_counter()
    iters, rates = _calibrate(runner, seconds)
    cal_s = time.perf_counter() - t0

    findings, notes, probe_log = [], [], []
    for p in nd.PROBES:
        per_launch = max(4, iters[p] // launches)
        t, wall, f = None, 0.0, []
        for launch in range(launches):
            t, w = runner.run(p, per_launch, t)
            wall += w
            lf, ln = nd.analyze_probe(runner, p, t, device_ids)
            for x in lf:
                x.detail["launch"] = launch
            f += lf
            notes += [x for x in ln if x not in notes]
        nd.free(t)
        findings += f
        nd_cores = {(x.device, x.core) for x in f if x.kind == "ND"}
        wrong_cores = {(x.device, x.core) for x in f if x.kind != "ND"}
        probe_log.append(
            {
                "probe": p,
                "wall_s": round(wall, 2),
                "launches": launches,
                "iters": per_launch,
                "nd": len(nd_cores),
                "wrong": len(wrong_cores),
            }
        )
        logger.info(f"{p:12s} {wall:7.1f} s  ND cores {len(nd_cores):4d}  stable-wrong cores {len(wrong_cores):4d}")

    verdicts = nd.localize(findings)
    for line in notes:
        logger.warning(line)
    for v in verdicts:
        v["identity"] = identity.get(v["device"])
        logger.error(_fmt_core(v, identity))
    for x in findings:
        logger.info(f"  {x.probe:12s} dev {x.device:2d} core {x.core} {x.kind:9s} {x.detail}")

    report = {
        "host": socket.gethostname(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "devices": device_ids,
        "identity": identity,
        "grid": [gx, gy],
        "seconds_per_probe": seconds,
        "launches": launches,
        "inject": inject.__dict__ if inject else None,
        "calibration_s": round(cal_s, 1),
        "rates_it_per_s": {k: round(v, 2) for k, v in rates.items()},
        "stages": {p: sorted(probe.stages) for p, probe in nd.PROBES.items()},
        "probes": probe_log,
        "verdicts": verdicts,
        "findings": [x.__dict__ | {"core": list(x.core)} for x in findings],
        "notes": notes,
    }
    out_dir = Path(os.environ.get("ND_REPORT_DIR", "generated/nd_stage"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"nd_stage_{socket.gethostname()}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    logger.info(f"report: {path}")
    nd.log_nd_report(mesh_device, device_ids, identity, findings, verdicts, len(nd.PROBES) * launches, (gx, gy))

    if inject and os.environ.get("ND_INJECT_FAIL") != "1":
        flagged = {(x.probe, x.core) for x in findings}
        missed = set(device_ids) - {x.device for x in findings}
        assert (
            flagged == {(inject.probe, inject.core)} and not missed
        ), f"ND_INJECT {inject}: flagged {sorted(flagged)}, devices missed {sorted(missed)}; see {path}"
        return

    n_nd = len({(x.device, x.core) for x in findings if x.kind == "ND"})
    n_wrong = len({(x.device, x.core) for x in findings if x.kind != "ND"})
    assert not findings, f"ND on {n_nd} cores, stable-wrong on {n_wrong} cores; see {path}\n" + "\n".join(
        _fmt_core(v, identity) for v in verdicts
    )
