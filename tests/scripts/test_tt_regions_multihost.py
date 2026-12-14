# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Multi-host regions files (scripts/tt_regions.py): one file over several machines (e.g. four LoudBoxes, two 1x4
rings each). No device and no Slurm needed: the machine's name comes from TT_REGIONS_HOST, your running jobs from
TT_REGIONS_JOBS."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "scripts" / "tt_regions.py"


def _run(*args: str, host: str | None = None, jobs: str | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("TT_REGIONS_HOST", "TT_REGIONS_JOBS")}
    if host is not None:
        env["TT_REGIONS_HOST"] = host
    if jobs is not None:
        env["TT_REGIONS_JOBS"] = jobs
    return subprocess.run([sys.executable, "-I", str(TOOL), *args], capture_output=True, text=True, env=env)


def _per_host(tmp: Path, host: str) -> Path:
    short = host.split("-")[-1]
    f = tmp / f"{short}.json"
    f.write_text(json.dumps({"host": host, "reset": "boards", "regions": [
        {"name": f"{short}-lb0", "devices": [0, 1, 2, 3], "mesh_shape": [1, 4]},
        {"name": f"{short}-lb1", "devices": [4, 5, 6, 7], "mesh_shape": [1, 4]}]}))
    return f


def _four_boxes(tmp: Path) -> Path:
    files = [_per_host(tmp, f"bh-lb-120-a0{i}u28") for i in range(4, 8)]
    out = tmp / "boxes.json"
    r = _run("merge", "--out", str(out), *map(str, files))
    assert r.returncode == 0, r.stderr
    return out


def test_merge_makes_one_file_over_the_hosts_and_check_accepts_the_same_ids_on_two_hosts(tmp_path):
    boxes = _four_boxes(tmp_path)
    doc = json.loads(boxes.read_text())
    assert len(doc["regions"]) == 8 and all(r["host"] and r["reset"] == "boards" for r in doc["regions"])
    r = _run("check", str(boxes))
    assert r.returncode == 0 and "share devices" not in r.stdout  # devices 0-3 on two hosts are different chips
    assert _run("hosts", str(boxes)).stdout.split() == [f"bh-lb-120-a0{i}u28" for i in range(4, 8)]


def test_merge_refuses_duplicate_names_and_regions_without_a_host(tmp_path):
    a = _per_host(tmp_path, "bh-lb-120-a04u28")
    r = _run("merge", "--out", str(tmp_path / "x.json"), str(a), str(a))
    assert r.returncode == 2 and "already taken" in r.stderr
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"regions": [{"name": "lb0", "devices": [0, 1, 2, 3]}]}))
    r = _run("merge", "--out", str(tmp_path / "y.json"), str(bare))
    assert r.returncode == 2 and "names no host" in r.stderr


def test_on_a_node_shell_and_count_see_only_that_hosts_regions(tmp_path):
    boxes = _four_boxes(tmp_path)
    r = _run("shell", str(boxes), host="bh-lb-120-a05u28")
    lines = r.stdout.splitlines()
    assert [ln.split("\t")[0] for ln in lines] == ["a05u28-lb0", "a05u28-lb1"]
    assert "TT_DEVICE_REGION_HOST=bh-lb-120-a05u28" in lines[0]
    assert _run("count", str(boxes), host="bh-lb-120-a05u28.cluster.local").stdout.strip() == "2"  # short name
    assert _run("count", str(boxes), host="slurm-login-01").stdout.strip() == "0"
    # Pinned to a region of another host, the node sees nothing: the step went to the wrong machine.
    assert _run("shell", str(boxes), "a06u28-lb1", host="bh-lb-120-a05u28").stdout == ""


def test_available_lists_regions_on_hosts_with_a_running_job(tmp_path):
    boxes = _four_boxes(tmp_path)
    r = _run("available", str(boxes), jobs="bh-lb-120-a05u28=101,bh-lb-120-a07u28=103")
    assert [ln.split("\t") for ln in r.stdout.splitlines()] == [
        ["a05u28-lb0", "bh-lb-120-a05u28", "101"], ["a05u28-lb1", "bh-lb-120-a05u28", "101"],
        ["a07u28-lb0", "bh-lb-120-a07u28", "103"], ["a07u28-lb1", "bh-lb-120-a07u28", "103"]]
    narrowed = _run("available", str(boxes), "a04u28-lb0,a07u28-lb1", jobs="bh-lb-120-a07u28=103")
    assert narrowed.stdout.split() == ["a07u28-lb1", "bh-lb-120-a07u28", "103"]
    assert _run("available", str(boxes), jobs="").stdout == ""


def test_a_single_machine_file_is_unchanged(tmp_path):
    f = tmp_path / "glx.json"
    f.write_text(json.dumps({"reset": "none", "regions": [{"name": "row0", "devices": [0, 4, 28, 24]},
                                                          {"name": "row1", "devices": [1, 5, 29, 25]}]}))
    assert _run("count", str(f), host="anything").stdout.strip() == "2"
    assert [ln.split("\t")[0] for ln in _run("shell", str(f), host="anything").stdout.splitlines()] == ["row0", "row1"]
    assert [ln.split("\t") for ln in _run("available", str(f), jobs="").stdout.splitlines()] == [
        ["row0", "", ""], ["row1", "", ""]]
