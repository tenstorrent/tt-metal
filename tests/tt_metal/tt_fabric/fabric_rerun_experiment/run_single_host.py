# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run clean QuietBox 2 fabric rerun cells, saving all three censuses and both workload logs."""

import argparse
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from fabric_census import HERE, ROOT, host_state, link_changes, run_logged, write_json
from fabric_rerun_experiment import passed_ranks


def snapshot(folder, name):
    nodes = sorted(Path("/dev/tenstorrent").glob("[0-9]*"))
    if len(nodes) != 4:
        raise RuntimeError(f"Expected four QuietBox 2 nodes, found {nodes}")
    data = host_state(nodes)
    db = folder / f"{name}.sqlite"
    run_logged(
        [
            sys.executable,
            ROOT / "tools/triage/check_eth_status.py",
            "--dev=all",
            "--llm-output",
            f"--sqlite-output-path={db}",
        ],
        folder / f"{name}.log",
    )
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        rows = list(conn.execute("select * from check_eth_status"))
    links = {f"{r['Dev']}/{r['Loc']}": dict(r) for r in rows}
    data["links"] = links
    write_json(folder / f"{name}.json", data)
    if len(links) != len(rows) or any(sum(r["Dev"] == str(i) for r in rows) != 4 for i in range(4)) or len(links) != 16:
        raise RuntimeError(f"Incomplete QuietBox 2 Ethernet census in {db}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["collective", "idle", "cpp-2d", "mux-1d", "mux-2d", "queued", "two-rank"])
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument(
        "--soak-seconds", type=int, default=0, help="Duration of checked traffic in the first run of each pair"
    )
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--rank-binding", type=Path, help="Two-rank hardware binding for the two-rank case")
    parser.add_argument("--baseline-open-s", type=float, help="Reference open time from the first S0 run")
    args = parser.parse_args()
    if args.rank_binding and args.case != "two-rank":
        parser.error("--rank-binding requires the two-rank case")
    if args.soak_seconds < 0 or (args.soak_seconds and args.case != "collective"):
        parser.error("Soak duration requires a collective and must be nonnegative")
    if args.pairs < 1 or (args.baseline_open_s is not None and not args.baseline_open_s > 0):
        parser.error("Pairs and reference time must be positive")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    baseline = args.baseline_open_s
    summary = {
        "host": socket.gethostname(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "case": args.case,
        "python": sys.executable,
        "started": time.time(),
        "pairs": [],
        "requested_pairs": args.pairs,
        "soak_seconds": args.soak_seconds,
        "rank_binding": str(args.rank_binding or HERE / "qb2_two_rank.yaml") if args.case == "two-rank" else None,
        "runtime_env": {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "TT_METAL_HOME",
                "TT_METAL_CACHE",
                "TT_METAL_DISABLE_MULTI_AERISC",
                "TT_METAL_OPERATION_TIMEOUT_SECONDS",
                "TT_METAL_SLOW_DISPATCH_MODE",
            )
        },
    }
    for number in range(1, args.pairs + 1):
        folder = out / f"pair-{number:03}"
        folder.mkdir()
        record = {"pair": number, "r5": None, "r6": None}
        summary["pairs"].append(record)
        try:
            before = snapshot(folder, "C0")
            if before["visible_device_holders"]:
                raise RuntimeError("Devices are already in use")
            for label, census in (("run", "C1"), ("rerun", "C2")):
                result = folder / f"{label}.json"
                soak = args.soak_seconds if label == "run" else 0
                if args.case == "two-rank":
                    command = [
                        "tt-run",
                        "--rank-binding",
                        args.rank_binding or HERE / "qb2_two_rank.yaml",
                        "--mpi-args",
                        "--oversubscribe",
                        "--job-timeout",
                        "180",
                        ROOT / "build/test/tt_metal/tt_fabric/test_infra/test_tt_fabric",
                        "--test_config",
                        ROOT / "tests/tt_metal/tt_fabric/test_infra/test_yamls/test_fabric_sanity_common.yaml",
                        "--filter",
                        "name.AllToAllUnicastMesh",
                    ]
                elif args.case == "cpp-2d":
                    command = [sys.executable, HERE / "single_host_cpp_probe.py", result]
                else:
                    probe_case = "collective" if args.case == "queued" and label == "rerun" else args.case
                    command = [
                        sys.executable,
                        HERE / "single_host_probe.py",
                        probe_case,
                        result,
                        "--soak-seconds",
                        str(soak),
                    ]
                try:
                    log = folder / f"{label}.log"
                    started = time.monotonic()
                    run_logged(command, log, timeout=900 + soak)
                    if args.case == "two-rank":
                        success = {"rank_success": "All tests completed successfully", "require_traffic_count": True}
                        ranks = passed_ranks(log.read_text(errors="replace"), success)
                        if ranks != {0, 1}:
                            raise RuntimeError(f"All-to-all traffic was not verified on both ranks in {log}")
                        write_json(
                            result,
                            {"open_s": None, "process_s": time.monotonic() - started, "ranks_passed": sorted(ranks)},
                        )
                    record[label] = json.loads(result.read_text())
                    if label == "rerun":
                        record["r5"] = True
                except (RuntimeError, subprocess.SubprocessError):
                    if label == "rerun":
                        record["r5"] = False
                    raise
                finally:
                    after = snapshot(folder, census)
                    record[census] = link_changes(before["links"], after["links"])
                    record[census]["shm_added"] = sorted(set(after["shm"]) - set(before["shm"]))
                    record[census]["shm_removed"] = sorted(set(before["shm"]) - set(after["shm"]))
                if baseline is None:
                    baseline = record[label]["open_s"]
                if after["visible_device_holders"]:
                    raise RuntimeError(f"Devices are still in use after {label}")
                before = after
            if record["C1"]["issues"] or record["C2"]["issues"]:
                record["r6"] = False
            elif record["rerun"]["open_s"] is not None:
                record["r6"] = record["rerun"]["open_s"] <= 1.5 * baseline
        except (RuntimeError, OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as error:
            record["error"] = str(error)
            raise
        finally:
            summary.update(baseline_open_s=baseline, finished=time.time())
            write_json(out / "summary.json", summary)
        print(f"Pair {number}: R5={record['r5']} R6={record['r6']}", flush=True)
    return 0 if all(p["r6"] is not False for p in summary["pairs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
