# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""scripts/exabox/xrun on a Slurm login node with a regions file over several hosts: it picks a free region on a host
with a running job of yours, holds it (a login-node lock) and pins the step there. Dry runs: no Slurm, no device; the
running jobs come from TT_REGIONS_JOBS."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
XRUN = ROOT / "scripts" / "exabox" / "xrun"


def _regions(tmp: Path) -> Path:
    doc = {"reset": "boards", "regions": [
        {"name": f"{box}-lb{i}", "host": f"bh-lb-{box}", "devices": [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]}
        for box in ("a04u32", "a08u32") for i in (0, 1)]}
    f = tmp / "boxes.json"
    f.write_text(json.dumps(doc))
    return f


def _xrun(tmp: Path, regions: Path, jobs: str, **env: str) -> subprocess.CompletedProcess:
    full = {k: v for k, v in os.environ.items() if not k.startswith(("TT_DEVICE_", "NODE_JOB", "XRUN_", "TT_REGIONS"))}
    full.update(XRUN_MODE="login", XRUN_DRY_RUN="1", TT_DEVICE_REGIONS=str(regions), TT_REGIONS_JOBS=jobs,
                XRUN_REGION_LOCK_DIR=str(tmp / "locks"), XRUN_REGION_POLL_S="1", XRUN_LOGS=str(tmp / "logs"),
                XRUN_DATA=str(tmp), EVAL_RUNS_DIR=str(tmp / "runs"), EVAL_SQLITE_PATH=str(tmp / "db" / "x.db"))
    full.update(env)
    return subprocess.run([str(XRUN), "run", "true"], capture_output=True, text=True, env=full, timeout=60)


def _picked(r: subprocess.CompletedProcess) -> dict:
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("[xrun:login]"))
    return dict(w.split("=", 1) for w in line.split()[1:3])


def test_picks_a_region_on_a_host_with_a_running_job(tmp_path):
    r = _xrun(tmp_path, _regions(tmp_path), "bh-lb-a08u32=201")
    assert r.returncode == 0, r.stderr
    got = _picked(r)
    assert got["NODE_JOB"] == "201" and got["TT_DEVICE_REGION"] in ("a08u32-lb0", "a08u32-lb1")


def test_a_held_region_is_skipped_and_all_busy_waits(tmp_path):
    regions = _regions(tmp_path)
    key = subprocess.run(["bash", "-c", f"readlink -f {regions} | sha1sum | cut -c1-12"], capture_output=True,
                         text=True).stdout.strip()
    (tmp_path / "locks").mkdir()
    held = []
    for name in ("a08u32-lb0",):
        fd = os.open(tmp_path / "locks" / f"{key}.{name}.lock", os.O_WRONLY | os.O_CREAT)
        fcntl.flock(fd, fcntl.LOCK_EX)
        held.append(fd)
    r = _xrun(tmp_path, regions, "bh-lb-a08u32=201")
    assert _picked(r)["TT_DEVICE_REGION"] == "a08u32-lb1"
    fd = os.open(tmp_path / "locks" / f"{key}.a08u32-lb1.lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    held.append(fd)
    r = _xrun(tmp_path, regions, "bh-lb-a08u32=201", XRUN_REGION_WAIT_S="2")
    assert r.returncode == 3 and "busy; waiting" in r.stderr
    for fd in held:
        os.close(fd)


def test_a_pinned_region_goes_to_its_host_and_no_host_up_waits(tmp_path):
    regions = _regions(tmp_path)
    r = _xrun(tmp_path, regions, "bh-lb-a04u32=101,bh-lb-a08u32=201", TT_DEVICE_REGION="a04u32-lb1")
    assert _picked(r) == {"NODE_JOB": "101", "TT_DEVICE_REGION": "a04u32-lb1"}
    r = _xrun(tmp_path, regions, "", XRUN_REGION_WAIT_S="2")
    assert r.returncode == 3 and "no region" in r.stderr
    r = _xrun(tmp_path, regions, "bh-lb-a04u32=101", TT_DEVICE_REGION="nope")
    assert r.returncode == 2 and "no region named nope" in r.stderr


def test_a_single_host_file_keeps_node_job(tmp_path):
    f = tmp_path / "glx.json"
    f.write_text(json.dumps({"reset": "none", "regions": [{"name": "row0", "devices": [0, 4, 28, 24]}]}))
    r = _xrun(tmp_path, f, "", NODE_JOB="999")
    assert _picked(r) == {"NODE_JOB": "999", "TT_DEVICE_REGION": ""}
