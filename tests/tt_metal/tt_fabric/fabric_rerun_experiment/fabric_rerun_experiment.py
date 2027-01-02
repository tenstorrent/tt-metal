# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run the clean W1/W2 baseline across a two-node allocation, or exercise W1 on two local mock ranks."""

import argparse
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from fabric_census import HERE, ROOT, link_changes, run_logged, write_json


def census(folder, name, hosts):
    dest = folder / name
    dest.mkdir()
    if not hosts:
        return {}
    run_logged(
        [
            "srun",
            "--nodes=2",
            "--ntasks=2",
            "--ntasks-per-node=1",
            "--nodelist",
            ",".join(hosts),
            sys.executable,
            HERE / "fabric_census.py",
            dest,
        ],
        dest / "census.log",
    )
    samples = [json.loads(path.read_text()) for path in dest.glob("*.json")]
    if {s["host"].split(".")[0] for s in samples} != {h.split(".")[0] for h in hosts}:
        raise RuntimeError(f"Missing host census in {dest}")
    if any(s["visible_device_holders"] for s in samples):
        raise RuntimeError(f"Hardware still in use at {dest}")
    return {s["host"]: s for s in samples}


def diff_census(before, after):
    changes = {}
    for host, left in before.items():
        right = after[host]
        # An uncabled external port can report Down. Keep it visible for the cabling audit,
        # and compare every endpoint seen up at either boundary.
        keys = {
            key
            for sample in (left, right)
            for key, row in sample["links"].items()
            if row["Port Status"] == "Up" or row["Link"] == "Up" or row["RX Link Up"] == "Up"
        }
        links = link_changes(
            {k: v for k, v in left["links"].items() if k in keys},
            {k: v for k, v in right["links"].items() if k in keys},
        )
        changes[host] = {
            "links": links,
            "observed_ports": len(keys),
            "baseline_down": sorted(k for k, v in left["links"].items() if v["Port Status"] == "Down"),
            "shm_added": sorted(set(right["shm"]) - set(left["shm"])),
            "shm_removed": sorted(set(left["shm"]) - set(right["shm"])),
            "mpi_session_dirs_added": sorted(set(right["mpi_session_dirs"]) - set(left["mpi_session_dirs"])),
        }
    return changes


def passed_ranks(output, case):
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
    tagged = re.findall(r"\[\d+,(\d+)\]<stdout>:(.*)", plain)
    ranks = {int(rank) for rank, line in tagged if case["rank_success"] in line}
    if case.get("require_traffic_count"):
        ran = {int(rank) for rank, line in tagged if re.search(r"Tests: [1-9]\d* executed, 0 failed", line)}
        ranks &= ran
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--hosts", help="Two allocated cabled Galaxy hostnames in ring order")
    parser.add_argument("--tcp-interface", default="ens5f0np0")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the commands without launching ranks or reading hardware"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    hosts = args.hosts.split(",") if args.hosts else []
    if args.hosts and (len(hosts) != 2 or len(set(hosts)) != 2 or not all(hosts)):
        parser.error("--hosts requires two distinct hostnames")
    if not args.dry_run and not args.output:
        parser.error("--output must name a new shared directory for an actual run")
    launcher = ["tt-run", "--mesh-graph-descriptor", config["mesh"], "--job-timeout", "900"]
    if args.mock:
        launcher += ["--mock-cluster-rank-binding", config["mock_binding"], "--mpi-args", "--oversubscribe"]
    else:
        launcher += ["--hosts", args.hosts, "--tcp-interface", args.tcp_interface]
    cases = {k: v for k, v in config["workloads"].items() if not args.mock or k == "W1"}
    if args.dry_run:
        for name, case in cases.items():
            print(name, json.dumps(launcher + case["command"]))
        return
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "launcher_host": socket.gethostname(),
        "hosts": hosts,
        "mock": args.mock,
        "cells": {},
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "endings_not_run": ["E1", "E2", "E3", "E4", "E5", "E6"],
    }
    for name, case in cases.items():
        folder = out / name
        folder.mkdir()
        result = {"command": launcher + case["command"], "rerun_passed": None, "r6": None}
        summary["cells"][name] = result
        try:
            before = census(folder, "C0", hosts)
            for phase, checkpoint in (("run", "C1"), ("rerun", "C2")):
                start = time.monotonic()
                log = folder / f"{phase}.log"
                try:
                    run_logged(result["command"], log, timeout=1020)
                    ranks = passed_ranks(log.read_text(errors="replace"), case)
                    if ranks != {0, 1}:
                        raise RuntimeError(f"{phase} did not confirm the workload on both ranks in {log}")
                    result[phase] = {"process_s": time.monotonic() - start, "ranks_passed": sorted(ranks)}
                    if phase == "rerun":
                        result["rerun_passed"] = True
                except (RuntimeError, subprocess.SubprocessError):
                    if phase == "rerun":
                        result["rerun_passed"] = False
                    raise
                finally:
                    after = census(folder, checkpoint, hosts)
                    result[checkpoint] = diff_census(before, after)
                    before = after
            if any(host["links"]["issues"] for c in ("C1", "C2") for host in result[c].values()):
                result["r6"] = False
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            result["error"] = str(error)
            raise
        finally:
            write_json(out / "dual-host-summary.json", summary)
    return int(any(cell["r6"] is False for cell in summary["cells"].values()))


if __name__ == "__main__":
    sys.exit(main())
