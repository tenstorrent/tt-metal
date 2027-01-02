# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The two-host fabric rerun campaign: every cell of the YAML (a workload under a clean close or an ending),
then the immediate rerun with no reset, with a read-only census of both hosts before, between and after.

    census C0 -> workload under the cell's ending -> C1 -> the same workload clean -> C2 -> verdict

Cells are grouped (the YAML's `group`): cluster validation (--validate-command, the site's recover-hosts: a reset
and a validation of both hosts) runs before each group and never inside one, so a group's run/rerun pairs
measure the no-reset rerun. A rerun that fails ends the group (the record says which cell and what the census
saw); the next group starts with its validation. Cells whose ending is a failure (`expect: fail`) run only with
--include-failures, after every clean group.
"""

import argparse
import json
import os
import queue
import threading
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from fabric_census import ROOT, write_json
from fabric_rerun_experiment import census, diff_census, passed_ranks

HERE = Path(__file__).resolve().parent
PROBE_LINE = re.compile(r"\[probe r=(\d+)\] (\S+) t=([\d.]+)")
FABRIC_UP = re.compile(r"\[\d+,(\d+)\]<stdout>:.*Fabric Initialized with config")


def ssh(host, script, timeout=120):
    """Run `script` on `host`: inside a Slurm allocation through srun (no keys needed), otherwise over ssh."""
    job = os.environ.get("SLURM_JOB_ID")
    cmd = (
        ["srun", "--overlap", f"--jobid={job}", "-N1", "-n1", "-w", host, "bash", "-c", script]
        if job
        else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host, script]
    )
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not r.stdout.strip():
        r.stdout = (r.stdout.strip() + f" [rc={r.returncode} {r.stderr.strip()[:200]}]").strip()
    return r


def kill_ranks(host, pattern):
    """SIGKILL every process on host whose command line has `pattern`, except the tt-run-rank wrappers (their
    command line carries the program's too). The bracket keeps pgrep from matching this shell."""
    needle = pattern[:-1] + "[" + pattern[-1] + "]"
    script = (
        f"for p in $(pgrep -u $USER -f '{needle}'); do c=$(cat /proc/$p/comm 2>/dev/null); "
        f'[ "$c" != tt-run-rank ] && [ "$c" != pgrep ] && kill -9 $p && echo killed $p $c; done'
    )
    return ssh(host, script).stdout.strip()


class Launched:
    """tt-run as a child in its own session, its output streamed to a log and scanned for the cell's trigger."""

    def __init__(self, cmd, log, timeout, env=None):
        self.cmd, self.log, self.timeout = cmd, log, timeout
        self.lines = []
        self.t0 = time.monotonic()
        # The cell's TT_* variables go through tt-run's own environment: it forwards every exported TT_* variable
        # to every rank's app context (a -x in --mpi-args lands only in the first one).
        self.proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env={**os.environ, **(env or {})},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    def run(self, on_trigger=None, trigger=None, settle=0.0):
        """Read to the end; call on_trigger once, `settle` seconds after `trigger(lines)` first holds. The output
        is read on a thread so the settle and the wall clock are checked twice a second even while the ranks are
        silent (a W3 rank prints nothing during its 60 s of collectives)."""
        fired, armed_at = False, None
        lines = queue.Queue()
        reader = threading.Thread(
            target=lambda: ([lines.put(x) for x in self.proc.stdout], lines.put(None)), daemon=True
        )
        reader.start()
        with self.log.open("w") as out:
            while True:
                try:
                    line = lines.get(timeout=0.5)
                except queue.Empty:
                    line = ""
                if line is None:
                    break
                if line:
                    out.write(line)
                    out.flush()
                    self.lines.append(line)
                now = time.monotonic()
                if on_trigger and not fired:
                    if armed_at is None and trigger(self.lines):
                        armed_at = now
                    if armed_at is not None and now - armed_at >= settle:
                        fired = True
                        out.write(f"[campaign] trigger at {time.time():.3f}: {on_trigger(self)}\n")
                        out.flush()
                if now - self.t0 > self.timeout:
                    out.write(f"[campaign] wall clock {self.timeout}s: SIGINT to tt-run, then SIGKILL\n")
                    self.proc.send_signal(signal.SIGINT)
                    try:
                        self.proc.wait(90)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    break
        rc = self.proc.wait()
        return {"exit": rc, "wall_s": round(time.monotonic() - self.t0, 1), "fired": fired}


def both_ranks_up(lines):
    return {m.group(1) for line in lines for m in [FABRIC_UP.search(line)] if m} >= {"0", "1"}


def both_ranks_opened(lines):
    return {m.group(1) for line in lines for m in [PROBE_LINE.search(line)] if m and m.group(2) == "open_done"} >= {
        "0",
        "1",
    }


def probe_times(lines):
    """Per rank, the probe's event timestamps (S10: the skew between the hosts at close)."""
    out = {}
    for line in lines:
        m = PROBE_LINE.search(line)
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
    return out


def launcher(config, args, cell, env, job_timeout):
    cmd = ["tt-run", "--mesh-graph-descriptor", config["mesh"], "--job-timeout", str(job_timeout)]
    mpi = []
    if args.mock:
        cmd += ["--mock-cluster-rank-binding", config["mock_binding"]]
        mpi.append("--oversubscribe")
    else:
        cmd += ["--hosts", args.hosts, "--tcp-interface", args.tcp_interface]
    if mpi:
        cmd += ["--mpi-args", " ".join(mpi)]
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--hosts", help="Two allocated cabled Galaxy hostnames in ring order")
    parser.add_argument("--tcp-interface", default="ens5f0np0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cells", help="Comma-separated cell ids to run (default: all clean cells)")
    parser.add_argument("--include-failures", action="store_true", help="Also run the cells that expect to fail")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--validate-command",
        help="Run before each group through `bash -ic` with HOSTS=A,B (recover-hosts on Exabox); non-zero stops the campaign",
    )
    parser.add_argument("--skip-first-validation", action="store_true", help="The pair was validated just before")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    hosts = args.hosts.split(",") if args.hosts else []
    if args.hosts and len(hosts) != 2:
        parser.error("--hosts requires two hostnames")
    wanted = set(args.cells.split(",")) if args.cells else None
    cells = [
        c
        for c in config["cells"]
        if (wanted is None or c["id"] in wanted) and (args.include_failures or c.get("expect") != "fail")
    ]
    cells.sort(key=lambda c: c.get("expect") == "fail")  # every clean cell before any failure cell
    for c in cells:
        c.setdefault("group", c["id"])
    if args.dry_run:
        for c in cells:
            w = config["workloads"][c["workload"]]
            print(
                c["id"],
                json.dumps(launcher(config, args, c, c.get("env", {}), c.get("job_timeout", 900)) + w["command"]),
            )
        return 0
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "launcher_host": socket.gethostname(),
        "hosts": hosts,
        "mock": args.mock,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "cells": {},
        "validations": {},
    }

    def validate(group):
        if not args.validate_command or args.mock:
            return True
        if args.skip_first_validation and not summary["validations"]:
            summary["validations"][group] = {"skipped": "validated before the job"}
            return True
        log = out / f"validate-{group}.log"
        t0 = time.monotonic()
        with log.open("w") as stream:
            rc = subprocess.run(
                ["bash", "-ic", args.validate_command],
                env={**os.environ, "HOSTS": ",".join(hosts)},
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                timeout=3600,
            ).returncode
        text = log.read_text(errors="replace")
        healthy = rc == 0 and "Unhealthy" not in text and "FAULTY LINKS" not in text
        summary["validations"][group] = {
            "rc": rc,
            "healthy": healthy,
            "wall_s": round(time.monotonic() - t0),
            "log": str(log),
        }
        print(f"[campaign] validation before {group}: rc={rc} healthy={healthy}", flush=True)
        write_json(out / "campaign-summary.json", summary)
        return healthy

    current_group, group_failed = None, False
    for cell in cells:
        if cell["group"] != current_group:
            current_group, group_failed = cell["group"], False
            if not validate(current_group):
                print(f"[campaign] cluster validation failed before {current_group}: stopping", flush=True)
                return 2
        if group_failed:
            summary["cells"][cell["id"]] = {
                "workload": cell["workload"],
                "verdict": "skipped: earlier cell of the group failed",
            }
            continue
        w = config["workloads"][cell["workload"]]
        for n in range(cell.get("repeat", 1)):
            cid = cell["id"] + (f"#{n + 1}" if cell.get("repeat", 1) > 1 else "")
            folder = out / cid.replace("#", "-")
            folder.mkdir()
            env = {**config.get("env", {}), **cell.get("env", {})}
            if args.mock:
                env["TT_PROBE_CHECK"] = "0"  # mock devices compute nothing
            rec = {
                "workload": cell["workload"],
                "ending": cell.get("ending", "none"),
                "expect": cell.get("expect", "pass"),
            }
            summary["cells"][cid] = rec
            try:
                before = census(folder, "C0", hosts)
                for phase in ("run", "rerun"):
                    e = dict(env)
                    ending = cell.get("ending", "none") if phase == "run" else "none"
                    if phase == "rerun":
                        e.pop("TT_PROBE_FAULT", None)
                    cmd = launcher(config, args, cell, e, cell.get("job_timeout", 900) if phase == "run" or ending == "none" else 900)  # a clean cell's rerun is the same run again
                    cmd += [
                        str(x)
                        .replace("{work_seconds}", str(cell.get("work_seconds", 10)))
                        .replace("{root}", os.getcwd())
                        for x in w["command"]
                    ]
                    rec[f"{phase}_command"] = cmd
                    rec[f"{phase}_env"] = e
                    job = Launched(cmd, folder / f"{phase}.log", timeout=cell.get("wall_s", 1020), env=e)
                    action, trigger = None, None
                    if ending in ("ctrl_c", "kill_rank", "kill_daemon", "kill_all"):
                        trigger = both_ranks_opened if cell["workload"] == "W3" else both_ranks_up
                        victim = hosts[cell.get("host", 1)] if hosts else socket.gethostname()
                        if ending == "ctrl_c":
                            action = lambda j: (j.proc.send_signal(signal.SIGINT), "SIGINT to tt-run")[1]
                        elif ending == "kill_rank":
                            action = lambda j: f"kill_rank {victim}: " + kill_ranks(victim, w["pattern"])
                        elif ending == "kill_daemon":
                            action = (
                                lambda j: f"kill prted on {victim}: "
                                + ssh(victim, "pkill -9 -u $USER -x prted; echo rc=$?").stdout.strip()
                            )
                        elif ending == "kill_all":
                            action = lambda j: "; ".join(
                                f"{h}: " + kill_ranks(h, w["pattern"]) for h in (hosts or [victim])
                            )
                    result = job.run(action, trigger, settle=cell.get("settle_s", 5.0))
                    text = "".join(job.lines)
                    result["ranks_passed"] = sorted(passed_ranks(text, w))
                    result["probe_times"] = probe_times(job.lines)
                    for key, pat in (
                        ("router_sync_timeout", "Fabric Router Sync: Timeout"),
                        ("try_resetting", "Try resetting the board"),
                        ("skipping_risc_reset", "Skipping RISC reset"),
                        ("waiting_for_lock", "Waiting for lock"),
                        ("job_end", r"\[tt-run\] job end: .*"),
                    ):
                        m = re.search(pat, text)
                        result[key] = m.group(0)[:200] if m else None
                    rec[phase] = result
                    checkpoint = "C1" if phase == "run" else "C2"
                    after = census(folder, checkpoint, hosts)
                    rec[checkpoint] = diff_census(before, after)
                    before = after
                    if phase == "run" and ending == "none" and result["ranks_passed"] != [0, 1] and cell.get("expect") != "fail":
                        break  # the clean run itself failed: no rerun; the group ends below (a cell expected to fail reruns)
                if "rerun" in rec:
                    rr = rec["rerun"]
                    r5 = rr["ranks_passed"] == [0, 1] and rr["exit"] == 0
                    r6 = not any(h["links"]["issues"] for c in ("C1", "C2") for h in rec[c].values())
                    rec["R5"], rec["R6"] = r5, r6
                    rec["verdict"] = "pass" if r5 and r6 else "rerun failed" if not r5 else "link counters moved"
                else:
                    rec["verdict"] = "clean run failed" + (
                        " (router sync timeout)" if rec["run"].get("router_sync_timeout") else ""
                    )
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                rec["error"] = str(error)
                rec["verdict"] = "error"
            write_json(out / "campaign-summary.json", summary)
            print(f"[campaign] {cid}: {rec['verdict']}", flush=True)
            if rec["verdict"] != "pass":
                print(
                    f"[campaign] {cid} ended group {current_group}; the next group starts with a validation", flush=True
                )
                group_failed = True
                break
    failed = [k for k, v in summary["cells"].items() if v.get("verdict") not in ("pass",)]
    print(f"[campaign] done: {len(summary['cells']) - len(failed)} passed, {len(failed)} not", flush=True)
    return 1 if any(v.get("expect") != "fail" and v.get("verdict") != "pass" for v in summary["cells"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
