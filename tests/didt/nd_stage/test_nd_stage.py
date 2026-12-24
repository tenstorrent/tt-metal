# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0
"""ND stage gate: a matmul probe on every core of every chip, checked on the core itself.

The probe drives unpack -> SrcA/B, FPU matmul with K=256 per block into fp32 DEST, and sums the partials by packer L1
accumulation (the production spill path). The output stays fp32, so a single mantissa-LSB flip survives into the
compared bytes.

The target is a Blackhole Galaxy: the probe runs on all 32 chips at once, on the full worker grid of each (12x10 = 120
cores). Every core compares every iteration with its own iteration 0. Iteration 0 is also compared across all cores
and chips, which catches a core that is stably wrong. Each ND record carries a per-bit flip histogram and the face
columns hit.

Wall time is ~ ND_PROBE_SECONDS plus compile and calibration.

Env:
  ND_PROBE_SECONDS  seconds of probe running (default 20)
  ND_LAUNCHES       program launches (default 1). The iterations are split evenly, so the running time stays
                    ND_PROBE_SECONDS while kernel load, go and done happen that many times. Every launch is
                    checked. For a core that fails when a kernel starts, not while it runs
  ND_REPORT_DIR     where the JSON report goes (default generated/nd_stage)
  ND_INJECT         positive control, x,y[@iter]: flip one output bit on that core (every device). The test then
                    passes only if exactly that core is flagged. iter 0 exercises the consensus path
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


def _fmt_core(v, identity):
    line = f"dev {v['device']:2d} core ({v['core'][0]},{v['core'][1]}): FAIL {nd.signature(v)}"
    if loc := nd.where(identity, v["device"]):
        line += f" | {loc}"
    return line


@skip_for_wormhole_b0("The probe targets the Blackhole matmul di/dt fault")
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
    logger.info(f"nd_stage: {len(device_ids)} devices, grid {gx}x{gy}, {seconds:.0f} s in {launches} launches")

    t0 = time.perf_counter()
    iters, rate = runner.calibrate(seconds)
    cal_s = time.perf_counter() - t0
    per_launch = max(4, iters // launches)
    logger.info(f"calibrate {rate:.1f} it/s -> {launches} launches x {per_launch} iters")

    findings, notes = [], []
    t, wall = None, 0.0
    for launch in range(launches):
        t, w = runner.run(per_launch, t)
        wall += w
        lf, ln = nd.analyze(runner, t, device_ids)
        for x in lf:
            x.detail["launch"] = launch
        findings += lf
        notes += [x for x in ln if x not in notes]
    nd.free(t)
    n_nd = len({(x.device, x.core) for x in findings if x.kind == "ND"})
    n_wrong = len({(x.device, x.core) for x in findings if x.kind != "ND"})
    logger.info(f"ran {wall:.1f} s  ND cores {n_nd}  stable-wrong cores {n_wrong}")

    verdicts = nd.summarize(findings)
    for line in notes:
        logger.warning(line)
    for v in verdicts:
        v["identity"] = identity.get(v["device"])
        logger.error(_fmt_core(v, identity))
    for x in findings:
        logger.info(f"  dev {x.device:2d} core {x.core} {x.kind:9s} {x.detail}")

    report = {
        "host": socket.gethostname(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "devices": device_ids,
        "identity": identity,
        "grid": [gx, gy],
        "seconds": seconds,
        "launches": launches,
        "iters_per_launch": per_launch,
        "inject": inject.__dict__ if inject else None,
        "calibration_s": round(cal_s, 1),
        "rate_it_per_s": round(rate, 2),
        "wall_s": round(wall, 2),
        "verdicts": verdicts,
        "findings": [x.__dict__ | {"core": list(x.core)} for x in findings],
        "notes": notes,
    }
    out_dir = Path(os.environ.get("ND_REPORT_DIR", "generated/nd_stage"))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"nd_stage_{socket.gethostname()}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    logger.info(f"report: {path}")
    nd.log_nd_report(mesh_device, device_ids, identity, findings, verdicts, launches, (gx, gy))

    if inject and os.environ.get("ND_INJECT_FAIL") != "1":
        flagged = {x.core for x in findings}
        missed = set(device_ids) - {x.device for x in findings}
        assert (
            flagged == {inject.core} and not missed
        ), f"ND_INJECT {inject}: flagged {sorted(flagged)}, devices missed {sorted(missed)}; see {path}"
        return

    assert not findings, f"ND on {n_nd} cores, stable-wrong on {n_wrong} cores; see {path}\n" + "\n".join(
        _fmt_core(v, identity) for v in verdicts
    )
