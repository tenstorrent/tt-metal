#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Compare two ways of warming the kernel cache on one board, each against a plain run of its own branch.

  ours = mock warm (tests/plugins/mock_warm_driver.py): the tests run first on a mock of the board, in a child
         process, and the kernels they queue are built in one batch; then the real tests run.
  llk  = up-front collect (tests/plugins/up_front_collect.py, llk_helper_library), inline mode: the tests run
         first on the real device with dispatch blocked, the collected programs compile in parallel, then the
         real tests run, all in one pytest session.

Variants: ours-plain, llk-plain, ours-warm, llk-warm. Every run gets its own empty TT_METAL_CACHE. Rounds
alternate the order (ABBA) so a slow drift of the host does not favour one side.

CPU clock: before each run a gate waits until the host is not clamped (a short all-core load probe reaches
--gate-frac of the job's baseline, and the hottest Tenstorrent chip is at most --max-chip-c). During each run the
highest core clock is sampled; a run with more than --clamp-budget of its time clamped (highest core under
--clamp-frac of the baseline) is invalid and repeated, up to --attempts times. All attempts are recorded.

Stdlib only. Usage (see warm_cmp.sbatch):
  warm_cmp.py run --ours <worktree> --llk <worktree> --out <dir> [--sets ccl_smoke,distributed_ln] [--rounds 2]
  warm_cmp.py summary --out <dir>

The run directories keep the full pytest logs and the warm's board capture; those hold board identifiers. Share
results.jsonl and summary.html (numbers and test ids only), not the run directories.
"""

from __future__ import annotations

import argparse
import html
import json
import multiprocessing
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

SETS = {
    # The Galaxy sanity "Fabric CCL tests" pytest lines that are the same on both branches, in one session.
    "ccl_smoke": [
        "tests/nightly/tg/ccl/test_all_to_all_combine_6U.py::test_all_to_all_combine_8x4[wormhole_b0-dram_in_l1_out_axis0-bfloat16-None-num_links_4-2-dense-s2-7000-8-256-32-8x4_grid-False-fabric_2d]",
        "tests/nightly/tg/ccl/test_all_gather.py::test_all_gather_async[wormhole_b0-mesh_device0-normal-2-1-1-fabric_linear-DRAM_memconfig-sd35_prompt_check-3links]",
        "tests/nightly/tg/ccl/test_minimal_reduce_scatter_async.py::test_reduce_scatter_async[wormhole_b0-mesh_device0-2-1-1-fabric_ring-mem_config_input0-mem_config_rs0-batch_8-perf-4links]",
        "tests/nightly/tg/ccl/test_all_to_all_dispatch_6U.py::test_all_to_all_dispatch_8x4[wormhole_b0-l1_in_dram_out-DataType.BFLOAT16-None-4-s2-7168-8-256-32-8x4_grid-False-fabric_1d_line]",
        "tests/nightly/tg/ccl/test_all_broadcast.py::test_all_broadcast_trace[wormhole_b0-mesh_device0-device_params0-3-mem_config0-deepseek_1]",
        "tests/nightly/tg/ccl/test_all_reduce.py::test_line_all_reduce_on_TG_rows_post_commit[wormhole_b0-device_params0-ReduceType.Sum-8x4_grid-8-BufferType.DRAM-DataType.BFLOAT16-4-2-per_chip_output_shape0-Layout.TILE]",
        "--timeout=300",
    ],
    # The Galaxy distributed ops CI job.
    "distributed_ln": ["tests/ttnn/distributed/test_distributed_layernorm_TG.py"],
    # The Galaxy CCL CI job (60 min on CI). test_neighbor_pad_async.py differs between the two branches.
    "tg_ccl": ["tests/nightly/tg/ccl", "--ignore", "tests/nightly/tg/ccl/moe"],
}

# Where each warm's real pass starts: the kernel cache is listed there, so later kernel dirs are real-run misses.
REAL_START = {
    "ours": re.compile(r"MOCK_WARM_DRIVER: real run starts"),
    "llk": re.compile(r"UP_FRONT_INLINE: compile step took .*starting the real pass"),
}
JIT_STATS = re.compile(r"JIT cache stats: (\d+)/(\d+) hits")
SUMMARY = re.compile(r"=+ (.*\b(passed|failed|error|skipped|deselected)\b.*) in [\d.]+s")
FEATURE_LINE = re.compile(r"(MOCK_WARM_DRIVER|UP_FRONT_[A-Z_]+): ")


def variants(args):
    return {
        "ours-plain": dict(side="ours", wt=args.ours, extra=[], env={}),
        "llk-plain": dict(side="llk", wt=args.llk, extra=[], env={}),
        "ours-warm": dict(
            side="ours",
            wt=args.ours,
            extra=["-p", "tests.plugins.mock_warm_driver", f"--mock-warm-timeout={args.warm_timeout}"],
            env={},
        ),
        "llk-warm": dict(side="llk", wt=args.llk, extra=["-p", "tests.plugins.up_front_collect"], env={"UP_FRONT_INLINE": "1"}),
    }


# ---- host clock and chip temperature -------------------------------------------------------------------------


def core_mhz():
    """Current clock of every core, MHz (cpufreq; /proc/cpuinfo when cpufreq is absent)."""
    out = []
    for p in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        try:
            out.append(int(p.read_text()) / 1000)
        except (OSError, ValueError):
            pass
    if not out:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("cpu MHz"):
                out.append(float(line.split(":")[1]))
    return out


def chip_temp_c():
    """Hottest Tenstorrent chip (tt-kmd hwmon), or None when the driver exposes none."""
    hottest = None
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() not in ("wormhole", "blackhole", "grayskull"):
                continue
            for t in hw.glob("temp*_input"):
                c = int(t.read_text()) / 1000
                hottest = c if hottest is None else max(hottest, c)
        except (OSError, ValueError):
            continue
    return hottest


def _spin(stop_at):
    x = 0
    while time.monotonic() < stop_at:
        x += 1


def loaded_mhz(seconds=3.0):
    """Mean core clock while every core spins: what the host can sustain right now."""
    stop_at = time.monotonic() + seconds
    procs = [multiprocessing.Process(target=_spin, args=(stop_at,)) for _ in range(os.cpu_count() or 1)]
    for p in procs:
        p.start()
    time.sleep(seconds * 0.6)
    samples = []
    while time.monotonic() < stop_at - 0.1:
        m = core_mhz()
        if m:
            samples.append(statistics.mean(m))
        time.sleep(0.2)
    for p in procs:
        p.join()
    return statistics.median(samples) if samples else None


def gate(args, baseline, log):
    """Wait until the host is not clamped and the chips have cooled. Returns what the gate saw."""
    t0 = time.monotonic()
    while True:
        mhz, temp = loaded_mhz(), chip_temp_c()
        ok = (mhz is None or mhz >= args.gate_frac * baseline) and (temp is None or temp <= args.max_chip_c)
        waited = time.monotonic() - t0
        if ok or waited >= args.gate_wait:
            res = dict(ok=ok, waited_s=round(waited, 1), probe_mhz=mhz and round(mhz), chip_c=temp)
            log(f"gate {'pass' if ok else 'TIMEOUT'}: {res}")
            return res
        time.sleep(20)


# ---- one run -------------------------------------------------------------------------------------------------


def proc_tree(root):
    """pid -> (ppid, cmdline) of root and all its descendants."""
    table = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            ppid = int(stat[stat.rfind(")") + 2 :].split()[1])
            table[int(d.name)] = (ppid, (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"))
        except (OSError, ValueError, IndexError):
            continue
    keep, frontier = {}, [root]
    while frontier:
        pid = frontier.pop()
        if pid in table and pid not in keep:
            keep[pid] = table[pid]
            frontier += [c for c, (pp, _) in table.items() if pp == pid]
    return keep


def role(pid, root, cmdline):
    if pid == root:
        return "pytest"
    if "--mock-warm-node-ids" in cmdline:
        return "warm_child"
    if "capture_board_snapshot" in cmdline:
        return "capture"
    return "other"


def vm_kib(pid, key):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


class Sampler(threading.Thread):
    """Every 0.5 s: highest and mean core clock, hottest chip, memory of every python process of the run."""

    def __init__(self, root):
        super().__init__(daemon=True)
        self.root, self.stop, self.rows, self.peak = root, threading.Event(), [], {}

    def run(self):
        t0 = time.monotonic()
        while not self.stop.is_set():
            mhz = core_mhz()
            row = dict(
                t=round(time.monotonic() - t0, 1),
                max_mhz=round(max(mhz)) if mhz else None,
                mean_mhz=round(statistics.mean(mhz)) if mhz else None,
                chip_c=chip_temp_c(),
                rss_kib=0,
            )
            for pid, (_, cmd) in proc_tree(self.root).items():
                if "python" not in cmd and "pytest" not in cmd:
                    continue
                r = role(pid, self.root, cmd)
                hwm = vm_kib(pid, "VmHWM")
                row["rss_kib"] += vm_kib(pid, "VmRSS")
                self.peak[r] = max(self.peak.get(r, 0), hwm)
            self.peak["sum_rss"] = max(self.peak.get("sum_rss", 0), row["rss_kib"])
            self.rows.append(row)
            self.stop.wait(0.5)


def kernel_dirs(cache):
    """<build key>/<kernel>/<hash> for every built kernel (<cache>/tt-metal-cache<build key>/kernels/<kernel>/<hash>)."""
    out = set()
    for kernels in cache.glob("tt-metal-cache*/kernels"):
        for kernel in kernels.iterdir():
            if kernel.is_dir():
                out.update(f"{kernels.parent.name}/{kernel.name}/{h.name}" for h in kernel.iterdir() if h.is_dir())
    return out


def du_bytes(path):
    r = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True)
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else 0


def outcomes(junit):
    """test id -> passed | failed | error | skipped, from pytest's JUnit XML."""
    res = {}
    try:
        root = ET.parse(junit).getroot()
    except (OSError, ET.ParseError):
        return res
    for tc in root.iter("testcase"):
        tid = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        kinds = {c.tag for c in tc}
        res[tid] = (
            "failed" if "failure" in kinds else "error" if "error" in kinds else "skipped" if "skipped" in kinds else "passed"
        )
    return res


def run_one(args, name, var, set_name, attempt, run_dir, baseline, log):
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = run_dir / "cache"
    shutil.rmtree(cache, ignore_errors=True)
    cache.mkdir()
    wt = Path(var["wt"])
    env = dict(os.environ)
    env.update(TT_METAL_HOME=str(wt), PYTHONPATH=str(wt), TT_METAL_CACHE=str(cache), **var["env"])
    env["PATH"] = f"{wt / 'python_env' / 'bin'}:{env['PATH']}"
    junit = run_dir / "junit.xml"
    cmd = [str(wt / "python_env" / "bin" / "python"), "-m", "pytest", *SETS[set_name], *var["extra"], f"--junitxml={junit}"]
    g = gate(args, baseline, log)
    log(f"run {set_name} {name} attempt {attempt}: {' '.join(cmd[2:])}")
    rec = dict(set=set_name, variant=name, side=var["side"], attempt=attempt, gate=g)
    t0 = time.monotonic()
    with open(run_dir / "pytest.log", "w") as out:
        p = subprocess.Popen(cmd, cwd=wt, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", start_new_session=True)
        sampler = Sampler(p.pid)
        sampler.start()
        killer = threading.Timer(args.run_timeout, lambda: os.killpg(p.pid, signal.SIGKILL))
        killer.start()
        at_real, jit, summary, feature = None, None, None, []
        for line in p.stdout:
            out.write(line)
            if at_real is None and REAL_START[var["side"]].search(line):
                at_real = dict(t_s=round(time.monotonic() - t0, 1), dirs=kernel_dirs(cache), bytes=du_bytes(cache))
            if m := JIT_STATS.search(line):
                jit = [int(m[1]), int(m[2])]
            if m := SUMMARY.search(line):
                summary = m[1]
            if FEATURE_LINE.search(line) and "warm on the mock" not in line:
                feature.append(line.strip()[:400])
        rc = p.wait()
        killer.cancel()
        sampler.stop.set()
        sampler.join()
    wall = time.monotonic() - t0
    end_dirs = kernel_dirs(cache)
    misses = sorted(end_dirs - (at_real["dirs"] if at_real else set()))
    by_key = {}
    for d in misses:
        k = d.split("/")[0]
        by_key[k] = by_key.get(k, 0) + 1
    clamp_at = args.clamp_frac * baseline
    rows = sampler.rows
    clamped = sum(1 for r in rows if r["max_mhz"] is not None and r["max_mhz"] < clamp_at)
    rec.update(
        rc=rc,
        timed_out=wall >= args.run_timeout,
        wall_s=round(wall, 1),
        real_start_s=at_real and at_real["t_s"],
        jit_hits=jit,
        summary=summary,
        feature_lines=feature,
        outcomes=outcomes(junit),
        cache_end_bytes=du_bytes(cache),
        kernel_dirs_end=len(end_dirs),
        cache_at_real_bytes=at_real and at_real["bytes"],
        kernel_dirs_at_real=at_real and len(at_real["dirs"]),
        real_run_new_dirs=len(misses),
        real_run_new_dirs_by_build_key=by_key,
        real_run_new_kernels=sorted({d.split("/")[1] for d in misses}),
        peak_kib=sampler.peak,
        clock=dict(
            baseline_mhz=round(baseline),
            clamp_below_mhz=round(clamp_at),
            clamped_frac=round(clamped / len(rows), 4) if rows else None,
            max_mhz_median=statistics.median([r["max_mhz"] for r in rows if r["max_mhz"]]) if rows else None,
            chip_c_max=max((r["chip_c"] for r in rows if r["chip_c"] is not None), default=None),
        ),
    )
    rec["valid"] = bool(rows) and rec["clock"]["clamped_frac"] <= args.clamp_budget and g["ok"]
    (run_dir / "clock.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run_dir / "real_run_new_dirs.txt").write_text("".join(d + "\n" for d in misses))
    if not args.keep_caches:
        shutil.rmtree(cache, ignore_errors=True)
    return rec


# ---- the matrix ----------------------------------------------------------------------------------------------


def cmd_run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "warm_cmp.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if args.custom:
        SETS["custom"] = args.custom.split()
    for side in ("ours", "llk"):
        py = Path(getattr(args, side)) / "python_env" / "bin" / "python"
        if not py.exists():
            sys.exit(f"{py} is missing: build the {side} worktree and create its python_env first")
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    log(f"governor: {gov.read_text().strip() if gov.exists() else 'n/a'}")
    time.sleep(args.settle)
    probes = [m for m in (loaded_mhz(5.0) for _ in range(3)) if m]
    baseline = args.baseline_mhz or (statistics.median(probes) if probes else None)
    if not baseline:
        sys.exit("cannot read the core clock (no cpufreq and no /proc/cpuinfo MHz)")
    log(f"baseline loaded clock {baseline:.0f} MHz; chip {chip_temp_c()} C")
    order = ["ours-plain", "llk-plain", "ours-warm", "llk-warm"]
    vs = variants(args)
    results = out / "results.jsonl"
    for rnd in range(args.rounds):
        for set_name in args.sets.split(","):
            for name in order if rnd % 2 == 0 else order[::-1]:
                for attempt in range(1, args.attempts + 1):
                    rec = run_one(args, name, vs[name], set_name, attempt, out / f"r{rnd}_{set_name}_{name}_a{attempt}",
                                  baseline, log)
                    rec["round"] = rnd
                    with open(results, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    log(f"  -> rc {rec['rc']} wall {rec['wall_s']} s hits {rec['jit_hits']} new dirs in real run "
                        f"{rec['real_run_new_dirs']} clamped {rec['clock']['clamped_frac']} valid {rec['valid']}")
                    if rec["valid"]:
                        break
    cmd_summary(args)


def cmd_summary(args):
    out = Path(args.out)
    recs = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines() if l.strip()]
    valid = [r for r in recs if r["valid"]]
    med = lambda xs: round(statistics.median(xs), 1) if xs else None
    rows = []
    for set_name in sorted({r["set"] for r in recs}):
        plain = {}
        for side in ("ours", "llk"):
            p = [r for r in valid if r["set"] == set_name and r["variant"] == f"{side}-plain"]
            plain[side] = p[0]["outcomes"] if p else {}
        for name in ["ours-plain", "ours-warm", "llk-plain", "llk-warm"]:
            rs = [r for r in valid if r["set"] == set_name and r["variant"] == name]
            if not rs:
                rows.append(dict(set=set_name, variant=name, n=0))
                continue
            base = plain[rs[0]["side"]]
            changed = sorted({t for r in rs for t, o in r["outcomes"].items() if base.get(t) and base[t] != o})
            rows.append(dict(
                set=set_name,
                variant=name,
                n=len(rs),
                invalid=sum(1 for r in recs if r["set"] == set_name and r["variant"] == name and not r["valid"]),
                wall_s=med([r["wall_s"] for r in rs]),
                real_start_s=med([r["real_start_s"] for r in rs if r["real_start_s"] is not None]),
                hits=rs[-1]["jit_hits"],
                real_new_dirs=med([r["real_run_new_dirs"] for r in rs]),
                summary=rs[-1]["summary"],
                verdict_changes=changed,
                pytest_peak_mib=med([r["peak_kib"].get("pytest", 0) / 1024 for r in rs]),
                warm_child_peak_mib=med([r["peak_kib"].get("warm_child", 0) / 1024 for r in rs]),
                sum_rss_peak_mib=med([r["peak_kib"].get("sum_rss", 0) / 1024 for r in rs]),
                cache_end_mb=med([r["cache_end_bytes"] / 1e6 for r in rs]),
                clamped=max(r["clock"]["clamped_frac"] or 0 for r in rs),
            ))
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    cols = ["set", "variant", "n", "invalid", "wall_s", "real_start_s", "hits", "real_new_dirs", "summary",
            "verdict_changes", "pytest_peak_mib", "warm_child_peak_mib", "sum_rss_peak_mib", "cache_end_mb", "clamped"]
    cell = lambda v: html.escape(", ".join(map(str, v)) if isinstance(v, list) else "" if v is None else str(v))
    table = "".join("<tr>" + "".join(f"<td>{cell(r.get(c))}</td>" for c in cols) + "</tr>" for r in rows)
    (out / "summary.html").write_text(
        "<title>Warm comparison</title><style>body{font:14px system-ui;padding:16px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}td:nth-child(-n+2){text-align:left}</style>"
        f"<h1>Mock warm vs up-front collect</h1><p>Medians over valid runs; wall and real-pass start in s, "
        f"memory in MiB, cache in MB; clamped = largest share of a run's samples with the host clock clamped.</p>"
        f"<table><tr>{''.join(f'<th>{c}</th>' for c in cols)}</tr>{table}</table>"
    )
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "verdict_changes"} | {"verdict_changes": len(r.get("verdict_changes", []))}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ours", required=True, help="worktree of the mock-warm branch (built, with python_env)")
    r.add_argument("--llk", required=True, help="worktree of the llk_helper_library branch (built, with python_env)")
    r.add_argument("--out", required=True)
    r.add_argument("--sets", default="ccl_smoke,distributed_ln", help=f"comma list of {', '.join(SETS)}")
    r.add_argument("--rounds", type=int, default=2)
    r.add_argument("--attempts", type=int, default=3, help="tries per run when the clock clamps")
    r.add_argument("--warm-timeout", type=int, default=1200, help="--mock-warm-timeout for ours-warm")
    r.add_argument("--run-timeout", type=int, default=5400, help="kill a run after this many seconds")
    r.add_argument("--baseline-mhz", type=float, default=0, help="loaded clock to hold; 0 = probe at job start")
    r.add_argument("--settle", type=int, default=30, help="idle seconds before the baseline probe")
    r.add_argument("--gate-frac", type=float, default=0.85, help="probe must reach this share of the baseline")
    r.add_argument("--max-chip-c", type=float, default=75.0, help="hottest chip must be at most this before a run")
    r.add_argument("--gate-wait", type=int, default=900, help="longest wait at the gate before running anyway")
    r.add_argument("--clamp-frac", type=float, default=0.7, help="highest core under this share = clamped")
    r.add_argument("--clamp-budget", type=float, default=0.02, help="largest clamped share of a valid run")
    r.add_argument("--custom", default="", help="pytest args of the set named custom (space-separated)")
    r.add_argument("--keep-caches", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    main()
