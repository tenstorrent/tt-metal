#!/usr/bin/env python3

# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Blackhole Galaxy system diagnostic tool (DRAFT).

Orchestrates: tt-smi snapshot validation, direct FW-telemetry-table reads,
reset stability loop, tt-metal deployment-test gtest invocation, the kmd_triage
first-step tools, the tt-triage ETH status read, the QSFP tests and the
sys-triage bundle where the host has the package, and the ERISC debug dump.
 Emits a single JSON pass/fail report, and records tt-telemetry for the length
of the run (diag/telemetry_record.py).

This file holds the CLI and the order the phases run in. What each tier runs is
in tiers.py; the phases themselves are in diag/.

Run via run_diag.sh which sets TT_METAL_HOME / PYTHONPATH / LD_LIBRARY_PATH.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import signal
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

# Run as a script this directory is already sys.path[0], but run_diag() is also a
# programmatic entry point, and a caller that loads this file by path need not
# have put the suite directory on the path for diag/ and tiers.py to import.
_SUITE_DIR = str(Path(__file__).resolve().parent)
if _SUITE_DIR not in sys.path:
    sys.path.insert(0, _SUITE_DIR)

from diag import telemetry_lease, telemetry_record  # noqa: E402
from diag.aer import AerWindow, check_aer, read_aer  # noqa: E402
from diag.busbar import BUSBAR_HANG, BUSBAR_LINK_FAULT, run_busbar, sel_power, sel_power_lines  # noqa: E402
from diag.captures import (  # noqa: E402
    CAPTURE_FINDING,
    PSU_AC_LOST,
    SEL_THERMAL,
    capture_events,
    check_psu_ac,
    check_sel_thermal,
    hsc_record,
    sel_lines,
    stage_captures,
)
from diag.common import default_tt_metal_path, log, print_phase_line, print_phase_summary  # noqa: E402
from diag.hooks import call_hook  # noqa: E402
from diag.device_tests import DIDT_RUNNERS, ETH_EXPECTED_LINKS_ENV, run_tests  # noqa: E402
from diag.end_open import END_FABRIC, end_delay, run_end_open  # noqa: E402
from diag.erisc_debug import DEFAULT_ERISC_ELF_DIR, run_erisc_debug  # noqa: E402
from diag.eth_status import run_eth_status  # noqa: E402
from diag.firmware import firmware_check  # noqa: E402
from diag.eth_summary import SUMMARY_FILE, render_eth_summary  # noqa: E402
from diag.hsc import judge_hsc, read_hsc_status  # noqa: E402
from diag.links import PAIR_S, SWEEP_S, SweepSkipped, name_chips, run_links  # noqa: E402
from diag.model import FAIL, PASS, SETUP_ERROR, SKIP, WARN, Check, Phase  # noqa: E402
from diag.qsfp import QSFP_TOOL_BIN, run_qsfp_tests  # noqa: E402
from diag import hooks, resets  # noqa: E402
from diag.resets import (  # noqa: E402
    REFUSED,
    RESET_FLAGS,
    fold_post_reset_snapshots,
    recount_chips,
    reset_loop,
    run_post_test_reset,
)
from diag.retest import DEFAULT_BOOTS, run_retest  # noqa: E402
from diag.sensors import Bmc, check_tray_power, latch_keep, read_power  # noqa: E402
from diag.snapshot import (  # noqa: E402
    DEFAULT_TT_SMI_PROVISIONED,
    collect_fru_info,
    detect_tt_smi_version,
    resolve_tt_smi,
    take_snapshot,
    unread_chips,
)
from diag.snapshot_checks import pcie_enum_check, validate_snapshot  # noqa: E402
from diag.sys_triage import SYS_TRIAGE_BIN, run_sys_triage  # noqa: E402
from diag.triage import TRIAGE_DIR_ENV, TRIAGE_SUBDIR, default_triage_dir, run_triage  # noqa: E402
from diag.verdict import attribute_causes, verdict_lines  # noqa: E402
from diag.busbar_plan import SMOKE_S, busbar_plan  # noqa: E402
from diag.stage_config import stage_config, with_trays  # noqa: E402
from tiers import DEPRECATED_TIER_ALIASES, TIERS, select_stages, smoke_cut  # noqa: E402


SNAPSHOT_OUT = Path(os.environ.get("TMPDIR") or "/tmp") / "diag_snapshot.json"  # a full /tmp: TMPDIR names another disk


def _positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return n


class DiagConfigError(ValueError):
    """A run option that names something that is not there; main() reports it as a usage error."""


def _non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return n


def _lease_ms(value: str) -> int:
    n = int(value)
    if n != 0 and n < telemetry_lease.MIN_MS:
        raise argparse.ArgumentTypeError(f"must be 0 or at least {telemetry_lease.MIN_MS}, got {value}")
    return n


def _telemetry_source(value: str) -> str:
    try:
        telemetry_record.Source.parse(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return value


def build_diag_arg_parser() -> argparse.ArgumentParser:
    """Build the diag CLI parser. Exposed so callers (e.g. run_health_check's
    subprocess wrapper) can introspect the accepted flags and stay in sync."""
    ap = argparse.ArgumentParser(description="diag tool")
    ap.add_argument("--tier", choices=[*TIERS, *DEPRECATED_TIER_ALIASES], required=True)
    ap.add_argument("--dry-run", action="store_true", help="Print intended subprocess calls; skip destructive steps.")
    ap.add_argument(
        "--skip-reset",
        action="store_true",
        help=(
            "Skip every reset, and so the retest: the reset loop, the post-test reset and the glx_reset before the "
            "links sweep. The sweep itself still runs on a link fault, on the unit as it is."
        ),
    )
    ap.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip the tests (gtests, pytests and the DIDT runner), the bus-bar and links stages and the retest.",
    )
    ap.add_argument(
        "--skip-triage",
        action="store_true",
        help="Skip the post-test reset and the triage tools entirely.",
    )
    ap.add_argument(
        "--triage-dir",
        type=Path,
        default=default_triage_dir(),
        help=f"Directory holding the triage scripts. Default: ${TRIAGE_DIR_ENV}, else <repo>/{TRIAGE_SUBDIR}.",
    )
    ap.add_argument(
        "--triage-gating",
        action="store_true",
        help=(
            "Let triage FAILs gate the run. Off by default: triage FAILs are held at WARN so a "
            "tool still bedding in cannot ticket the fleet. Findings are recorded either way."
        ),
    )
    ap.add_argument(
        "--skip-eth-status",
        action="store_true",
        help="Skip the ETH status read (two tt-triage check_eth_status reads) entirely.",
    )
    ap.add_argument(
        "--skip-qsfp-tests",
        action="store_true",
        help="Skip the QSFP tests entirely.",
    )
    ap.add_argument(
        "--qsfp-tool-path",
        help=f"The {QSFP_TOOL_BIN} binary. Default: whatever is on PATH (the syseng .deb installs it).",
    )
    ap.add_argument(
        "--qsfp-descriptor",
        type=Path,
        help=(
            "factory_system_descriptor.textproto, which gives the cage-attached links an expected "
            "partner. Without one only the soldered internal links are checked against a topology, "
            "and the cabling checks say so rather than reporting coverage they don't have. The links and ETH "
            "stages FAIL a QSFP-DD link down only when this file cables it; without it such a link is a WARN."
        ),
    )
    ap.add_argument(
        "--qsfp-gating",
        action="store_true",
        help=(
            "Let QSFP test FAILs gate the run. Off by default for the same reason as "
            "--triage-gating: findings are recorded either way, but a tool still bedding in "
            "cannot ticket the fleet."
        ),
    )
    ap.add_argument(
        "--skip-sys-triage",
        action="store_true",
        help="Skip the sys-triage bundle collection entirely.",
    )
    ap.add_argument(
        "--sys-triage-path",
        help=f"The {SYS_TRIAGE_BIN} binary. Default: whatever is on PATH (the syseng .deb installs it).",
    )
    ap.add_argument(
        "--bmc-ip",
        help="BMC address for sys-triage. Default: $BMC_IP. Without all three BMC values the phase reports SKIP.",
    )
    ap.add_argument("--bmc-user", help="BMC user for sys-triage. Default: $BMC_USER.")
    ap.add_argument(
        "--bmc-password",
        help=(
            "BMC password for sys-triage. Default: $BMC_PASSWORD, which is preferred: a flag value is "
            "visible in the process list. Passed on to sys-triage through its environment, never argv."
        ),
    )
    ap.add_argument(
        "--skip-erisc-debug",
        action="store_true",
        help="Skip the ERISC debug dump entirely.",
    )
    ap.add_argument(
        "--erisc-elf-dir",
        type=Path,
        default=DEFAULT_ERISC_ELF_DIR,
        help=(
            "ETH FW release ELFs (eth_init-vX.Y.Z.elf) for the ERISC debug dump. Default: %(default)s. "
            "A chip whose ELF is not there is not inspected, and the phase names the ELF it needs."
        ),
    )
    ap.add_argument(
        "--input-snapshot", type=Path, help="Use pre-captured tt-smi snapshot JSON instead of live tt-smi call."
    )
    ap.add_argument(
        "--tt-smi-path", help=f"tt-smi binary or repo path. Default: {DEFAULT_TT_SMI_PROVISIONED} else PATH."
    )
    ap.add_argument(
        "--gddr-mbytes",
        type=_positive_int,
        help=(
            "MB tested per GDDR controller by the GDDR tests (DRAM_TEST_MBYTES). Default: the test's "
            "own 32 MB of each 4 GB controller. The test clamps it to 4 GB - 16 MB - 2 KB."
        ),
    )
    ap.add_argument(
        "--boots",
        type=_positive_int,
        help=(
            "Boots every retest test runs on, counting the first run, in place of the tier's counts "
            "(install: 5). 1 runs each test once, with no retest round."
        ),
    )
    ap.add_argument(
        "--eth-expected-links",
        type=_non_negative_int,
        help=(
            "Ethernet links each chip must have up in the ETH tests (ETH_TEST_EXPECTED_LINKS), in place of "
            "the tier's (install: 10). 0 does not count them."
        ),
    )
    ap.add_argument(
        "--mgd",
        type=Path,
        help=(
            "Mesh graph descriptor every test and the DIDT runner open the mesh with (TT_MESH_GRAPH_DESC_PATH), "
            "relative to --tt-metal-path. Default: the caller's TT_MESH_GRAPH_DESC_PATH, else the single BH galaxy "
            "descriptor (the DIDT runner: its config's)."
        ),
    )
    ap.add_argument(
        "--tt-metal-path",
        type=Path,
        default=default_tt_metal_path(),
        help="tt-metal repo root (contains build/test/tt_metal/unit_tests_deployment).",
    )
    ap.add_argument(
        "--hsc-clear",
        action="store_true",
        help="After a run that loaded the chips, clear the tray HSCs' fault latches once per HSC with PMBus "
        "CLEAR_FAULTS, none when any HSC reads OFF (default: report them and keep them as found).",
    )
    ap.add_argument(
        "--stage-order",
        help="Run only these stages, named in run order: reset, the tier's tests by name, busbar, links, end (the "
        "post-test reset), eth.",
    )
    ap.add_argument("--reset-gate", metavar="CMD", help="Run before each reset; a non-zero exit skips that reset.")
    ap.add_argument(
        "--hook",
        metavar="SCRIPT",
        help="Called as SCRIPT <event> <step> <status> <outdir>, synchronously, at each event of "
        "diag.hooks.HOOK_EVENTS: stage-start and stage-end around each stage, before, load and after for "
        "the bus-bar steps (before rc 1 skips a step; no hook: a hook load, hook:<name>, is a "
        "SKIP), after at a reset that leaves chips missing.",
    )
    ap.add_argument(
        "--stage-config",
        type=Path,
        metavar="FILE",
        help="A JSON object of the caller's knobs, each optional (HEALTH_CHECK.md, Stage config).",
    )
    ap.add_argument(
        "--trays",
        metavar="V",
        help="Load only these trays, 1-4 comma-separated: --trays V added to each part step of the stage config's "
        "busbar_steps.",
    )
    ap.add_argument("--output", type=Path, default=Path("diag_report.json"))
    ap.add_argument("--snapshot-out", type=Path, default=SNAPSHOT_OUT)
    ap.add_argument(
        "--no-telemetry-record",
        action="store_true",
        help="Do not record tt-telemetry into <output dir>/telemetry/. Recording is on by default and never gates.",
    )
    ap.add_argument(
        "--telemetry-source",
        action="append",
        type=_telemetry_source,
        metavar="NAME=HOST:PORT",
        help=f"A tt-telemetry collector to record; repeatable. Default: {', '.join(telemetry_record.DEFAULT_SOURCES)}.",
    )
    ap.add_argument(
        "--telemetry-lease",
        type=_lease_ms,
        default=telemetry_lease.DEFAULT_MS,
        metavar="MS",
        help=(
            "Collection interval to lease from each source for the run (tt-telemetry 0.9.0 and later); 0 for none. "
            f"Default: %(default)s; at least {telemetry_lease.MIN_MS}."
        ),
    )
    return ap


# ─────────────────────────────────────────────────────────────────────────────
# Phase plumbing
# ─────────────────────────────────────────────────────────────────────────────


def _guarded(phase: Phase, error_check: str, error_status: str, body: Callable[[], None]) -> None:
    """Run a phase's body; an exception becomes one ``error_check`` at ``error_status``
    instead of taking the run, and the report, down with it."""
    try:
        body()
    except Exception as e:
        phase.error = repr(e)
        phase.add(Check(name=error_check, status=error_status, details=repr(e), ip="other"))


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_TRACE_LINE_RE = re.compile(r"^(\d+\.\s|Location:)")


def _short_error(e: Exception, lines: int = 2) -> str:
    """An error's first message lines on one line, without colour codes or the stack trace under them."""
    text = [" ".join(ln.split()) for ln in _ANSI_RE.sub("", str(e)).splitlines()]
    return "; ".join([ln for ln in text if ln and not _TRACE_LINE_RE.match(ln)][:lines])


def recount_after_tests(snapshot: Callable[[], dict]) -> Check:
    """The chip count from a fresh snapshot after the tests. A snapshot that
    cannot be taken (tt-smi cannot read a chip, or is gone) is a FAIL with its reason."""
    name = "pcie_enum_count_after_tests"
    try:
        snap = snapshot()
    except Exception as e:
        return Check(name=name, status=FAIL, details=f"no snapshot after the tests: {_short_error(e)}", ip="other")
    return pcie_enum_check(snap.get("device_info") or [], name)


def _begin(name: str) -> float:
    telemetry_record.mark("phase", name, edge="start")
    return time.time()


def _finish(report: dict, phase: Phase, t0: float, *, summary: bool) -> None:
    """Time, roll up, record and print a phase.

    ``summary`` prints the grouped per-check summary; without it the phase gets
    one rollup line, for phases that print their own per-step lines as they run.
    """
    phase.duration_s = time.time() - t0
    phase.rollup()
    telemetry_record.mark("phase", phase.name, edge="end", status=phase.status)
    report["phases"][phase.name] = asdict(phase)
    if summary:
        print_phase_summary(phase.name, report["phases"][phase.name])
    else:
        print_phase_line(report["phases"][phase.name])


def _print_overall(report: dict) -> None:
    # Separator delineates the live per-phase output above from the final
    # rollup below, so the OVERALL summary block is visually distinct.
    print("  " + "─" * 70)
    print(f"  OVERALL        {report['overall_status']}")
    # Per-phase rollup. For non-PASS phases, list the offending checks (ip:name=status).
    # A phase that does not gate says so on its own line: otherwise a reader
    # seeing a FAIL here above an OVERALL that is not FAIL would reasonably
    # conclude the report had contradicted itself.
    for phase_name, p in report["phases"].items():
        status = p["status"]
        # Only worth saying when there is something for it to explain: a passing
        # phase that does not gate looks no different from one that does.
        note = "" if p.get("gates", True) or status == PASS else "  (does not gate)"
        if status == PASS:
            print(f"    {phase_name:14} {status}")
            continue
        bad = [c for c in p["checks"] if c["status"] in (WARN, FAIL) or (c.get("data") or {}).get(SETUP_ERROR)]
        if bad:
            items = ", ".join(f"{c.get('ip','other')}:{c['name']}={c['status']}" for c in bad)
            print(f"    {phase_name:14} {status}{note} — {items}")
        else:
            print(f"    {phase_name:14} {status}{note}")


def _print_eth_summary(report: dict, output: Path, logs_dir: Path) -> None:
    """The ETH link summary, printed last and kept beside the logs. Rendered after
    the report is written, so a fault here costs the summary and nothing else."""
    summary_path = logs_dir / SUMMARY_FILE
    try:
        text = render_eth_summary(report, report_path=output, summary_path=summary_path)
    except Exception as e:
        log(f"could not render the ETH link summary: {e!r}")
        return
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text)
    except OSError as e:
        log(f"could not write {summary_path}: {e!r}")
    print("\n" + text, end="", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────


def _clears_capture(fn):
    """The run's captures end with it, even when it raises: a later run_diag in the process starts with none."""

    @functools.wraps(fn)
    def run(*a, **kw):
        try:
            return fn(*a, **kw)
        finally:
            hooks.CAPTURE = None

    return run


def overall_status(report: dict, known_dropped=()) -> str:
    """FAIL when the verdict is FAIL or a gating stage crashed; PASS when the verdict is a plain PASS; else WARN (the run
    found warnings, did not finish, had an unread HSC or ran nothing). A fault only on a known dropped tray is none."""
    final = verdict_lines(report, known_dropped)[-2].removeprefix("Final verdict: ")
    crashed = any(p.get("error") and p["status"] == FAIL for p in report["phases"].values() if p.get("gates", True))
    return FAIL if crashed or final.startswith("FAIL") else PASS if final == "PASS" else WARN


def _stops_its_recording(run: Callable[..., tuple[int, dict]]) -> Callable[..., tuple[int, dict]]:
    """However the pipeline ends, the recording it started stops: a caller that
    catches its exception is not left polling and leasing."""

    @functools.wraps(run)
    def wrapper(*args, **kwargs) -> tuple[int, dict]:
        before = telemetry_record.active()
        try:
            return run(*args, **kwargs)
        finally:
            if telemetry_record.active() is not before:
                telemetry_record.stop()

    return wrapper


@_clears_capture
@_stops_its_recording
def run_diag(
    tier: str,
    *,
    dry_run: bool = False,
    skip_reset: bool = False,
    skip_tests: bool = False,
    skip_triage: bool = False,
    skip_eth_status: bool = False,
    skip_qsfp_tests: bool = False,
    input_snapshot: Path | None = None,
    tt_smi_path: str | None = None,
    tt_metal_path: Path | None = None,
    gddr_mbytes: int | None = None,
    boots: int | None = None,
    eth_expected_links: int | None = None,
    mgd: Path | None = None,
    triage_dir: Path | None = None,
    triage_gating: bool = False,
    qsfp_tool_path: str | None = None,
    qsfp_descriptor: Path | None = None,
    qsfp_gating: bool = False,
    skip_sys_triage: bool = False,
    sys_triage_path: str | None = None,
    bmc_ip: str | None = None,
    bmc_user: str | None = None,
    bmc_password: str | None = None,
    hsc_clear: bool = False,
    stage_order: str | None = None,
    reset_gate: str | None = None,
    hook: str | None = None,
    stage_config: dict | None = None,
    skip_erisc_debug: bool = False,
    erisc_elf_dir: Path = DEFAULT_ERISC_ELF_DIR,
    output: Path = Path("diag_report.json"),
    snapshot_out: Path = SNAPSHOT_OUT,
    record_telemetry: bool = False,
    telemetry_sources: Sequence[str] | None = None,
    telemetry_lease_ms: int = telemetry_lease.DEFAULT_MS,
) -> tuple[int, dict]:
    """Run the full pipeline (snapshot → resets → tests → retest → bus-bar → links → triage → ETH status → QSFP tests
    → sys-triage → ERISC debug → AER).

    Programmatic entry point equivalent to the CLI: writes the JSON report to
    *output* (gtest logs to ``<output_dir>/logs/``) and returns
    ``(exit_code, report_dict)``. ``exit_code`` is ``1`` on FAIL, else ``0`` —
    identical to the process exit code produced by ``main()``. Unlike the CLI it
    records telemetry only when ``record_telemetry`` asks for it.
    """
    if tier in DEPRECATED_TIER_ALIASES:
        log(f"WARNING: tier '{tier}' is deprecated, running '{DEPRECATED_TIER_ALIASES[tier]}' instead")
        tier = DEPRECATED_TIER_ALIASES[tier]
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of: {', '.join(TIERS)}")
    plan = TIERS[tier]
    if stage_order is not None:
        plan = select_stages(plan, stage_order)
        log(f"--stage-order: running {stage_order}")
    if tt_metal_path is None:
        tt_metal_path = default_tt_metal_path()
    # Checked before anything runs: the output directory, the captures and the background reads come next.
    if mgd is not None:
        mgd = (mgd if mgd.is_absolute() else tt_metal_path / mgd).resolve()
        if not mgd.is_file():
            raise DiagConfigError(f"--mgd: mesh graph descriptor not found: {mgd}")
    if boots is not None and not plan.retest:
        log(f"WARNING: --boots {boots}: tier '{tier}' reruns no test, so every test runs once")

    started = datetime.now(timezone.utc)
    output_dir = output.resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = stage_config or {}
    smoke = bool(cfg.get("smoke"))
    if smoke:
        plan = smoke_cut(plan)
        log("smoke: one pre-test reset, no retest, bus-bar quiets capped, links tests limited to their first round")
    bmc = Bmc(dry_run, cfg.get("i2c_lock"))
    # Each stage event and reset also runs the captures into <output dir>/captures (power.tsv, vin.tsv, ...): reads
    # only (the run-start record clears the HSC fault bits once, and only with cfg start_clear_faults); their findings are
    # evidence in the captures phase.
    capture_lines: list[str] = []
    hooks.CAPTURE = None if dry_run else stage_captures(output_dir, cfg, capture_lines)

    # The BMC reads before the first stage overlap the snapshot and each other where they can: the SEL (PSU AC loss
    # counts only records added after it) and the FRU read freely; the trays' power (before anything loads or resets
    # them: an under-voltage latch already set is told apart from one this run set; the bricks matter after the load) and
    # the HSC run-start record take the one I2C lock, so they follow each other in one worker (the record first). _start joins them
    # before the first load or reset, which would mask what they read.
    fru_phase = Phase(name="snapshot")

    def _locked_reads() -> dict:
        hooks.capture("run-start", "-", "-")  # first: the power read below is the baseline after any clear
        return read_power(bmc, bricks=False)

    pool = ThreadPoolExecutor(3)
    sel_read, fru_read, power_read = (
        pool.submit(sel_lines, dry_run),
        pool.submit(collect_fru_info, fru_phase, dry_run),
        pool.submit(_locked_reads),
    )
    pool.shutdown(wait=False)
    if eth_expected_links is None:  # the caller's exported count wins over the tier's, as in the old runner
        ambient = os.environ.get(ETH_EXPECTED_LINKS_ENV, "")
        eth_expected_links = int(ambient) if ambient.isdigit() else plan.eth_expected_links
    # Settings every round of tests gets, the first boot's and the retest's alike.
    test_settings = {
        "gddr_mbytes": gddr_mbytes,
        "eth_expected_links": eth_expected_links,
        "skipped_fails": plan.skipped_fails,
        "mgd": mgd,
    }
    retest_boots = dict(plan.retest_boots) if boots is None else {name: boots for name in plan.retest}
    report = {
        "tool_version": "0.3.0-draft",
        "tier": tier,
        # Boots each retest test asks for, counting the first run (DEFAULT_BOOTS when the tier does not say).
        "retest_boots": {name: retest_boots.get(name, DEFAULT_BOOTS) for name in plan.retest},
        "eth_expected_links": eth_expected_links,
        "mgd": str(mgd) if mgd else None,
        "host": socket.gethostname(),
        "started_utc": started.isoformat(),
        "dry_run": dry_run,
        "tt_smi_version": None,
        "detected_board_rev": None,
        "phases": {},
    }

    # Started before the first phase so that every phase is recorded.
    recording_phase = None
    if record_telemetry:
        recording_phase = Phase(name="telemetry_recording", gates=False)
        recording_t0 = time.time()
        telemetry_dir = output.resolve().parent / "telemetry"
        _guarded(
            recording_phase,
            "telemetry_recording",
            WARN,
            lambda: telemetry_record.start(
                telemetry_dir, telemetry_record.resolve_sources(telemetry_sources), telemetry_lease_ms
            ),
        )

    # Phase 1: snapshot
    snap_phase = Phase(name="snapshot")
    t0 = _begin("snapshot")
    try:
        if input_snapshot:
            log(f"using input snapshot: {input_snapshot}")
            text = input_snapshot.read_text().strip()
            snap = json.loads(text) if text else {}
        else:
            tt_smi = resolve_tt_smi(tt_smi_path)
            version = detect_tt_smi_version(tt_smi)
            report["tt_smi_version"] = ".".join(str(x) for x in version) if version else None
            log(f"using tt-smi: {tt_smi} (version={report['tt_smi_version']})")
            snap = take_snapshot(tt_smi, snapshot_out)
        if snap:
            report["detected_board_rev"] = validate_snapshot(snap, snap_phase)
        else:  # a caller that took its own snapshot (one stage at a time) passes an empty one: nothing to judge
            snap_phase.add(
                Check(name="snapshot_capture", status=SKIP, details=f"not judged: {input_snapshot} is empty")
            )
    except Exception as e:
        snap_phase.error = repr(e)
        # The chips that read all ones, mapped now: the reset loop may renumber them.
        snap_phase.add(Check(name="snapshot_capture", status=FAIL, details=repr(e), parts=unread_chips(repr(e))))
    # Host FRU inventory (BMC identity: part numbers, serials, mfg dates) —
    # store-only forensics alongside the chip-level snapshot checks; runs even
    # when the tt-smi snapshot itself failed.
    fru_text = fru_read.result()
    snap_phase.checks.extend(fru_phase.checks)
    _finish(report, snap_phase, t0, summary=True)

    # Where every phase drops its raw tool output. Derived once: the reset
    # and gtest phases both write here, and collect_run_artifacts() attaches
    # whatever it finds, so a phase that writes elsewhere silently loses its
    # logs off the ticket.
    logs_dir = output_dir / "logs"
    resets.KNOWN_DROPPED.clear()
    resets.KNOWN_DROPPED.update([cfg["known_dropped_tray"]] if cfg.get("known_dropped_tray") else [])

    # The tests name each failing chip's tray serial from the same FRU text the report holds, so the two cannot
    # disagree, and a test needs neither sudo nor the BMC.
    if fru_text and "TT_FRU_FILE" not in os.environ:
        logs_dir.mkdir(parents=True, exist_ok=True)
        fru_file = logs_dir / "fru_print.txt"
        fru_file.write_text(fru_text)
        os.environ["TT_FRU_FILE"] = str(fru_file)

    # Phase 2: reset loop + per-reset snapshot revalidations
    reset_phase = Phase(name="reset_loop")
    post_reset_phases: list = []
    eth_after_phases: list[Phase] = []

    def _eth_after(label: str) -> None:
        # The ETH links as each reset leaves them, kept apart from the snapshot fold.
        p = Phase(name=f"eth_status_after_{label}")
        t = time.time()
        _guarded(
            p,
            "eth_status_read",
            WARN,
            lambda: run_eth_status(
                tt_metal_path, p, dry_run, logs_dir / p.name, interval_s=5, descriptor=qsfp_descriptor
            ),
        )
        p.duration_s = time.time() - t
        p.rollup()
        eth_after_phases.append(p)

    begun: set[str] = set()  # stages whose stage-start fired: each gets its stage-end

    def _start(stage: str) -> None:
        power_read.result(), sel_read.result()  # the startup reads end before the stage's first load or reset
        begun.add(stage)
        call_hook(hook, "stage-start", stage, "-", logs_dir, dry_run)

    def _end(stage: str, phase: Phase) -> None:
        if stage in begun:
            call_hook(hook, "stage-end", stage, phase.status, logs_dir, dry_run)

    # Only revalidate via fresh snapshots when running live (not --input-snapshot).
    snap_out_for_resets = None if input_snapshot else snapshot_out
    t0 = _begin("reset_loop")
    if skip_reset:
        reset_phase.add(Check(name="reset_loop", status=SKIP, details="--skip-reset"))
    elif not plan.resets:
        reset_phase.add(Check(name="reset_loop", status=SKIP, details=f"no pre-test resets for tier '{tier}'"))
    else:
        _start("reset")

        def _resets() -> None:
            reset_loop(
                resolve_tt_smi(tt_smi_path),
                plan.resets,
                reset_phase,
                dry_run,
                snapshot_out=snap_out_for_resets,
                post_reset_phases=post_reset_phases,
                logs_dir=logs_dir,
                gate=reset_gate,
                hook=hook,
                after_reset=_eth_after if plan.eth_after_reset and not skip_eth_status else None,
            )

        _guarded(reset_phase, "reset_loop", FAIL, _resets)
        if plan.incomplete_fails:
            # A qualification whose reset the gate refused did not test the boot it was to test: a setup error.
            for c in reset_phase.checks:
                if c.status == SKIP and c.details.startswith(REFUSED):
                    c.data[SETUP_ERROR] = f"reset refused: {c.details.removeprefix(REFUSED)}"
    # reset_loop prints its own per-reset lines as they run; rollup line only.
    _finish(report, reset_phase, t0, summary=False)
    _end("reset", reset_phase)
    fold_post_reset_snapshots(report, post_reset_phases)
    for p in eth_after_phases:
        report["phases"][p.name] = asdict(p)
        print_phase_summary(p.name, report["phases"][p.name])

    # The AER errors over the run (pcie_aer_delta): counted from here, after the resets above, to the end of the
    # run. Every reset below goes through aer_reset(), which counts up to it and from what it left.
    aer = AerWindow() if plan.aer_diff and not dry_run else None
    # The counters as they stand before the tests, for pcie_aer_diff, which reads them again before the post-test
    # reset (the chips re-enumerate there and restart them).
    aer_before = read_aer() if aer else {}

    def aer_reset(reset: Callable[[], bool]) -> bool:
        if aer:
            aer.mark()
        try:
            return reset()
        finally:
            if aer:
                aer.rebase()

    didt_tests = [t for t in plan.tests if t in DIDT_RUNNERS]

    def run_didt(phase: Phase, error_check: str) -> None:
        # The runner resets the galaxy before each of its attempts: aer_reset() keeps those resets, and the AER
        # errors they cause, out of the window. --skip-reset skips the runner, so no reset runs.
        def body() -> None:
            run_tests(tt_metal_path, didt_tests, phase, dry_run, logs_dir, skip_reset=skip_reset, mgd=mgd)

        _guarded(phase, error_check, FAIL, body if skip_reset else lambda: aer_reset(body))

    # Around the tests (and a didt_last DIDT run): the tray HSCs' input-voltage flags are read before and after, and
    # the chips are recounted after, with a fresh snapshot that runs even under --skip-reset (a weak bus bar often
    # drops a chip or latches a flag without failing the test that sagged it). Not on an input snapshot or a dry run:
    # no live hardware to read.
    live = not (input_snapshot or dry_run)

    def around_tests(phase: Phase, label: str, body: Callable[[], None]) -> None:
        hsc_before = read_hsc_status(bmc) if live else None
        body()
        if live:
            _guarded(phase, "hsc_input_status", WARN, lambda: judge_hsc(hsc_before, read_hsc_status(bmc), phase))
            after_out = snapshot_out.with_name(f"{snapshot_out.stem}_after_{label}.json")
            phase.add(recount_after_tests(lambda: take_snapshot(resolve_tt_smi(tt_smi_path), after_out)))

    # Phase 3: the tests, in the tier's order: gtests and pytests, then the DIDT runner (after the retest instead with
    # Tier.didt_last). Inside the AER window.
    test_phase = Phase(name="tests")

    t0 = _begin("tests")
    if plan.firmware_reads and not skip_tests and not dry_run:  # reads only, before the load
        _guarded(test_phase, "firmware_reads", WARN, lambda: test_phase.add(firmware_check(logs_dir / "firmware")))
    if skip_tests:
        test_phase.add(Check(name="tests", status=SKIP, details="--skip-tests"))
    elif not plan.tests and not plan.firmware_reads:
        test_phase.add(Check(name="tests", status=SKIP, details=f"no tests for tier '{tier}'", ip="other"))
    else:
        _start("tests")
        device_tests = [t for t in plan.tests if t not in DIDT_RUNNERS]

        def _tests() -> None:
            if device_tests:  # none when --stage-order picks only the DIDT runner
                _guarded(
                    test_phase,
                    "tests",
                    FAIL,
                    lambda: run_tests(tt_metal_path, device_tests, test_phase, dry_run, logs_dir, **test_settings),
                )
            if didt_tests and not plan.didt_last:
                run_didt(test_phase, "tests")

        around_tests(test_phase, "tests", _tests)
    # tests phase prints its own per-test lines as they run — no inline summary.
    _finish(report, test_phase, t0, summary=False)
    _end("tests", test_phase)

    # Phase 3b: retest (test -> reset -> test) for boot-dependent faults.
    if plan.retest:
        retest_phase = Phase(name="retest")
        t0 = _begin("retest")
        if skip_tests or skip_reset:
            retest_phase.add(
                Check(name="retest", status=SKIP, details="--skip-tests" if skip_tests else "--skip-reset", ip="other")
            )
        elif boots == 1:
            retest_phase.add(Check(name="retest", status=SKIP, details="--boots 1: one boot, no retest", ip="other"))
        elif plan.stop_at_failure and (
            failed := [
                c.name
                # The last snapshot after the resets is the one the verdict judges.
                for c in (
                    *reset_phase.checks,
                    *(post_reset_phases[-1][1].checks if post_reset_phases else ()),
                    *test_phase.checks,
                )
                if c.status == FAIL or (plan.incomplete_fails and c.data.get(SETUP_ERROR))
            ]
        ):
            details = f"{', '.join(failed)} failed or did not run on the first boot: no further boots"
            retest_phase.add(Check(name="retest", status=SKIP, details=details, ip="other"))
        else:

            def _retest() -> None:
                snap_phases = run_retest(
                    tt_smi_path,
                    tt_metal_path,
                    plan.retest,
                    plan.retest_reset,
                    test_phase,
                    retest_phase,
                    dry_run,
                    logs_dir,
                    snap_out_for_resets,
                    gate=reset_gate,
                    hook=hook,
                    boots=retest_boots,
                    around_reset=aer_reset,
                    incomplete_fails=plan.incomplete_fails,
                    **test_settings,
                )
                # In round order: normalize_health_report() judges the run on the last.
                for snap_phase in snap_phases:
                    report["phases"][snap_phase.name] = asdict(snap_phase)

            _guarded(retest_phase, "retest", FAIL, _retest)
        _finish(report, retest_phase, t0, summary=False)

    # Phase 3b, last: DIDT after the last boot (Tier.didt_last), whatever the boots found, as the deployment test ran it
    # once after all its iterations. The runner resets before each of its attempts.
    if plan.didt_last and didt_tests:
        didt_phase = Phase(name="didt")
        t0 = _begin("didt")
        # The DIDT runner resets on its own, outside the reset gate: once the gate refused a reset, it does not run.
        refused = [
            c["name"]
            for name in ("reset_loop", "retest")
            for c in report["phases"].get(name, {}).get("checks", [])
            if c["status"] == SKIP and REFUSED in c["details"]
        ]
        if skip_tests:
            didt_phase.add(Check(name="didt", status=SKIP, details="--skip-tests", ip="other"))
        elif refused:
            why = f"not run: the reset gate refused {', '.join(refused)}, and the DIDT runner resets"
            data = {SETUP_ERROR: why} if plan.incomplete_fails else {}
            didt_phase.add(Check(name="didt", status=SKIP, details=why, data=data, ip="other"))
        else:
            _start("didt")
            around_tests(didt_phase, "didt", lambda: run_didt(didt_phase, "didt"))
        _finish(report, didt_phase, t0, summary=False)
        _end("didt", didt_phase)

    # Phase 3b': the bus-bar stage (diag/busbar.py): the tier's load steps with the trays' HSCs polled.
    busbar_phase = None
    if plan.load_mode:
        busbar_phase = Phase(name="busbar")
        t0 = _begin("busbar")
        if skip_tests:
            busbar_phase.add(Check(name="busbar", status=SKIP, details="--skip-tests"))
        else:
            _start("busbar")
            steps = busbar_plan(plan.load_mode, cfg, smoke)
            _guarded(
                busbar_phase,
                "busbar",
                FAIL,
                lambda: run_busbar(
                    tt_metal_path,
                    steps,
                    busbar_phase,
                    bmc,
                    hook,
                    dry_run,
                    logs_dir,
                    gdir=cfg.get("galaxy_dir"),
                    quiet_cap_s=SMOKE_S if smoke else None,
                ),
            )
        _finish(report, busbar_phase, t0, summary=True)
        _end("busbar", busbar_phase)

    # Phase 3b'': the links stage (diag/links.py): the pair test, and the sweep after a link fault.
    if plan.links:
        links_phase = Phase(name="links")
        t0 = _begin("links")
        if skip_tests:
            links_phase.add(Check(name="links", status=SKIP, details="--skip-tests"))
        else:
            _start("links")

            def _links_reset() -> list[str] | None:
                """tt-smi -glx_reset with its rescan and recount: the chips still missing, None where there is no tt-smi;
                SweepSkipped when the reset gate refused it. --skip-reset skips the reset only: the sweep runs on the unit
                as it is."""
                if skip_reset:
                    return None
                try:
                    tt_smi = resolve_tt_smi(tt_smi_path)
                except SystemExit as e:
                    log(f"links sweep: no tt-smi ({e})")
                    return None
                sub = Phase(name="links_reset")
                aer_reset(
                    lambda: reset_loop(
                        tt_smi,
                        RESET_FLAGS,
                        sub,
                        dry_run,
                        logs_dir=logs_dir,
                        gate=reset_gate,
                        hook=hook,
                        name="reset_links_glx",
                    )
                )
                links_phase.checks.extend(sub.checks)
                refused = next((c.details for c in sub.checks if c.status == SKIP), None)
                if refused:
                    raise SweepSkipped(refused)
                return recount_chips()[1]

            link_fault = busbar_phase is not None and any(
                c.name in (BUSBAR_LINK_FAULT, BUSBAR_HANG) and c.status == FAIL for c in busbar_phase.checks
            )
            _guarded(
                links_phase,
                "links",
                FAIL,
                lambda: run_links(
                    tt_metal_path,
                    links_phase,
                    logs_dir,
                    int(cfg.get("pair_s", PAIR_S)),
                    cfg.get("sweep_s", SWEEP_S),
                    link_fault,
                    _links_reset,
                    dry_run,
                    max_rounds=1 if smoke else None,
                    cable_layouts=cfg.get("cable_layouts"),
                    descriptor=qsfp_descriptor,
                ),
            )
        _finish(report, links_phase, t0, summary=True)
        _end("links", links_phase)

    # Phase 3c: the PCIe AER counts the load added (pcie_aer_diff), read before the post-test reset re-enumerates the
    # chips. The phase is finished last, with the run's window (pcie_aer_delta), at the end.
    aer_phase = Phase(name="pcie_aer") if aer else None
    if aer_phase:
        _guarded(aer_phase, "pcie_aer_diff", WARN, lambda: check_aer(aer_phase, aer_before, read_aer()))

    # Phase 4: post-test reset. Its job is to hand phase 5 a freshly reset unit
    # and to guarantee the triage probes, which open every chip read-write,
    # never run concurrently with the tests.
    # --skip-reset, or --skip-triage without --stage-order, drops the reset only: the end open still runs.
    post_test_plan = () if skip_reset or (skip_triage and stage_order is None) else plan.post_test_resets
    if plan.post_test_resets:
        post_reset_phase = Phase(name="post_test_reset")
        t0 = _begin("post_test_reset")
        _start("end")
        if post_test_plan:
            aer_reset(
                lambda: run_post_test_reset(
                    tt_smi_path,
                    post_test_plan,
                    post_reset_phase,
                    dry_run,
                    reset_gate,
                    hook,
                    logs_dir / post_reset_phase.name,
                )
            )
            end_delay(cfg, dry_run)
        _guarded(
            post_reset_phase,
            END_FABRIC,
            FAIL,
            lambda: run_end_open(
                tt_metal_path, cfg, post_reset_phase, tt_smi_path, dry_run, logs_dir, gate=reset_gate, hook=hook
            ),
        )
        _finish(report, post_reset_phase, t0, summary=False)
        _end("end", post_reset_phase)

    # Phase 4b: the trays' power after the load and the resets, judged against the
    # reads before them; its causes name why a chip went missing. The latches are
    # cleared only with --hsc-clear after a run that loaded the chips.
    power_phase = Phase(name="tray_power")
    t0 = _begin("tray_power")
    loaded = bool(plan.tests or plan.load_mode) and not skip_tests
    keep = latch_keep(hsc_clear, loaded)
    power_causes: dict = {}

    def _power() -> None:
        power_causes.update(
            check_tray_power(
                power_phase, bmc, power_read.result(), keep, hsc_record(output_dir) if hooks.CAPTURE else []
            )
        )

    _guarded(power_phase, "tray_power", WARN, _power)
    _finish(report, power_phase, t0, summary=True)

    # Phase 5: triage tools, from tools/scaleout/kmd_triage in this repo.
    triage_phase = Phase(name="triage")
    t0 = _begin("triage")
    if skip_triage:
        triage_phase.add(Check(name="triage", status=SKIP, details="--skip-triage", ip="other"))
    elif not plan.triage:
        triage_phase.add(Check(name="triage", status=SKIP, details=f"no triage tools for tier '{tier}'", ip="other"))
    else:
        # Never let the triage phase take the run down: a crash here is lost
        # coverage, not a hardware finding.
        _guarded(
            triage_phase,
            "triage",
            WARN,
            lambda: run_triage(triage_dir, plan.triage, triage_phase, dry_run, logs_dir, triage_gating, tt_metal_path),
        )
    _finish(report, triage_phase, t0, summary=True)

    # Phase 6: the ETH status read. After the post-test reset and the triage
    # tools for the reason they sit there: it opens every chip, so it must not
    # overlap the tests. It reads the links as found and never resets, so on a
    # tier with no resets the state it reads is the one the unit was left in.
    # Unlike the triage and QSFP phases it gates: it is the flash tier's verdict.
    eth_phase = Phase(name="eth_status")
    t0 = _begin("eth_status")
    if skip_eth_status:
        eth_phase.add(Check(name="eth_status_read", status=SKIP, details="--skip-eth-status", ip="other"))
    elif not plan.eth_status:
        eth_phase.add(
            Check(name="eth_status_read", status=SKIP, details=f"no ETH status read for tier '{tier}'", ip="other")
        )
    else:
        _start("eth")
        # A crash here is lost coverage, not a hardware finding.
        _guarded(
            eth_phase,
            "eth_status_read",
            WARN,
            lambda: run_eth_status(tt_metal_path, eth_phase, dry_run, logs_dir, descriptor=qsfp_descriptor),
        )
    _finish(report, eth_phase, t0, summary=True)
    _end("eth", eth_phase)

    # Phase 7: the QSFP tests, when the host has the package. Last,
    # and after the post-test reset for the same two reasons the triage phase
    # sits there: it opens every chip, so it must not overlap the tests, and the
    # tool has no SIGBUS handler, so a concurrent reset would kill it outright
    # rather than being reported. Reading the links after that reset is also the
    # reading that matters — it is the state the machine is being left in.
    # The tool is still being validated against the fleet, so its findings are
    # recorded at their real severity but do not vote: --qsfp-gating is what
    # lets them, once the fleet data says they can be trusted.
    qsfp_phase = Phase(name="qsfp_tests", gates=qsfp_gating)
    t0 = _begin("qsfp_tests")
    if skip_qsfp_tests:
        qsfp_phase.add(Check(name="qsfp_collect", status=SKIP, details="--skip-qsfp-tests", ip="other"))
    elif not plan.qsfp_tests:
        qsfp_phase.add(Check(name="qsfp_collect", status=SKIP, details=f"no QSFP tests for tier '{tier}'", ip="other"))
    else:
        # Same rule as triage: a crash in an optional phase is lost
        # coverage, not a hardware finding, and must not take the run down.
        _guarded(
            qsfp_phase,
            "qsfp_collect",
            SKIP,
            lambda: run_qsfp_tests(
                tier,
                qsfp_phase,
                dry_run,
                logs_dir,
                qsfp_gating,
                binary_override=qsfp_tool_path,
                descriptor=qsfp_descriptor,
                detected_rev=report.get("detected_board_rev"),
            ),
        )
    _finish(report, qsfp_phase, t0, summary=True)

    # The stage captures' findings, the SEL and the kernel log since the run began:
    # evidence for the verdict rather than findings, so the phase never votes.
    captures_phase = Phase(name="captures", gates=False)
    t0 = _begin("captures")
    for line in capture_lines:
        captures_phase.add(Check(name=CAPTURE_FINDING, status=WARN, details=line, ip="other"))
    _guarded(
        captures_phase,
        "captures",
        SKIP,
        lambda: capture_events(captures_phase, dry_run, logs_dir, started, sel_read.result()),
    )
    _finish(report, captures_phase, t0, summary=True)
    # A PSU that lost AC during the run gates: the run's loads ran on a short feed.
    psu_phase = Phase(name="psu_ac")
    t0 = _begin("psu_ac")
    _guarded(
        psu_phase,
        PSU_AC_LOST,
        SKIP,
        lambda: check_psu_ac(psu_phase, sel_power(sel_read.result()), sel_power_lines(dry_run)),
    )
    _guarded(psu_phase, SEL_THERMAL, SKIP, lambda: check_sel_thermal(psu_phase, started, dry_run, sel_read.result()))
    _finish(report, psu_phase, t0, summary=True)

    # Phase 8: the sys-triage bundle, when the host has the package. After the
    # QSFP tests for the same reason they follow triage: it opens every chip
    # (tt-smi -s, tt-fw-terminal, the reset-unit scratch reads), so nothing may
    # run beside it. Forensics for a person rather than findings, so it never
    # votes.
    sys_triage_phase = Phase(name="sys_triage", gates=False)
    t0 = _begin("sys_triage")
    if skip_sys_triage:
        sys_triage_phase.add(Check(name="sys_triage", status=SKIP, details="--skip-sys-triage", ip="other"))
    elif not plan.sys_triage:
        sys_triage_phase.add(
            Check(name="sys_triage", status=SKIP, details=f"no sys-triage for tier '{tier}'", ip="other")
        )
    else:
        _guarded(
            sys_triage_phase,
            "sys_triage",
            SKIP,
            lambda: run_sys_triage(
                sys_triage_phase,
                dry_run,
                logs_dir,
                binary_override=sys_triage_path,
                bmc_ip=bmc_ip,
                bmc_user=bmc_user,
                bmc_password=bmc_password,
            ),
        )
    _finish(report, sys_triage_phase, t0, summary=True)

    # Phase 9: the ERISC debug dump. After every phase that drives the unit,
    # because it opens every chip and because what it records is the state
    # everything above left, failed tests included. It reads and never halts the
    # cores. Forensics, so it never votes.
    erisc_phase = Phase(name="erisc_debug", gates=False)
    t0 = _begin("erisc_debug")
    if skip_erisc_debug:
        erisc_phase.add(Check(name="erisc_debug", status=SKIP, details="--skip-erisc-debug", ip="other"))
    elif not plan.erisc_debug:
        erisc_phase.add(
            Check(name="erisc_debug", status=SKIP, details=f"no ERISC debug dump for tier '{tier}'", ip="other")
        )
    else:
        _guarded(
            erisc_phase,
            "erisc_debug",
            SKIP,
            lambda: run_erisc_debug(tt_metal_path, erisc_phase, dry_run, logs_dir, erisc_elf_dir),
        )
    _finish(report, erisc_phase, t0, summary=True)

    # Phase 10: the AER errors over the run, on a tier with aer_diff. Last, so the window spans every phase that
    # opens the chips, the ERISC debug dump included, and whatever was skipped. It reads only host sysfs. Left out
    # of the report when there is no window (dry run). Holds pcie_aer_diff as well (Phase 3c).
    if aer and aer_phase:  # the same phase as pcie_aer_diff above, which was read before the post-test reset
        t0 = _begin("pcie_aer")
        _guarded(aer_phase, "pcie_aer_delta", WARN, lambda: aer_phase.add(aer.check()))
        _finish(report, aer_phase, t0, summary=True)

    if recording_phase is not None:

        def _stop_recording() -> None:
            summary = telemetry_record.stop()
            if summary is not None:
                telemetry_record.add_source_checks(recording_phase, summary)
                telemetry_lease.add_check(recording_phase, summary)

        _guarded(recording_phase, "telemetry_recording", WARN, _stop_recording)
        _finish(report, recording_phase, recording_t0, summary=True)

    ended = datetime.now(timezone.utc)
    report["ended_utc"] = ended.isoformat()
    report["total_duration_s"] = (ended - started).total_seconds()
    # Only phases that gate reach the verdict. A non-gating phase still rolls up
    # and still prints, so its findings are as visible as anyone else's — it
    # simply has no vote, which is the one honest way to carry a tool whose
    # findings are worth recording before they are worth acting on.
    attribute_causes(report, power_causes)
    report["verdict"] = verdict_lines(report, sorted(resets.KNOWN_DROPPED))
    report["overall_status"] = overall_status(report, sorted(resets.KNOWN_DROPPED))
    if plan.incomplete_fails:
        # A qualification that did not run every test is no pass, whatever the unit did: its setup errors fail it.
        incomplete = [
            c["name"]
            for name in ("reset_loop", "tests", "retest", "didt")
            for c in report["phases"].get(name, {}).get("checks", [])
            if (c.get("data") or {}).get(SETUP_ERROR)
        ]
        if incomplete:
            report["incomplete"] = incomplete
            report["overall_status"] = FAIL
            report["verdict"].append(f"Incomplete: {', '.join(incomplete)} did not run, so the {tier} run FAILs")

    # Only the phases that write logs create this directory, and any of them can
    # be skipped — don't lose a completed run's report to a missing parent dir.
    output.parent.mkdir(parents=True, exist_ok=True)
    name_chips(report)  # each check names the chips and links it blames
    output.write_text(json.dumps(report, indent=2))
    log(f"wrote report: {output} (overall={report['overall_status']})")

    _print_overall(report)
    # A dry run reads nothing, so there is nothing to summarise.
    if plan.eth_summary and not dry_run:
        _print_eth_summary(report, output, logs_dir)
    # Last, so the end of the log says what needs fixing.
    print("  " + "─" * 70)
    for line in report["verdict"]:
        print(f"  {line}")
    return (0 if report["overall_status"] != FAIL else 1), report


def _exit_on_sigterm(signum, frame) -> None:
    """SIGTERM (the whole-run timeout, docker stop) as an exit, so the galaxy load stops the process groups of its
    programs on the way out: they are out of reach of a signal to this process's group."""
    raise SystemExit(128 + signum)


def main() -> int:
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    ap = build_diag_arg_parser()
    args = ap.parse_args()
    chosen = TIERS[DEPRECATED_TIER_ALIASES.get(args.tier, args.tier)]
    try:
        cfg = (
            stage_config(with_trays(args.stage_config, args.trays))
            if args.stage_config or args.trays is not None
            else None
        )
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if args.stage_order is not None:
        try:
            chosen = select_stages(chosen, args.stage_order)
        except ValueError as e:
            ap.error(str(e))
    if cfg and {"busbar_steps", "busbar_extra", "load_mode"} & cfg.keys() and not chosen.load_mode:  # would not run
        loaded = ", ".join(n for n, t in TIERS.items() if t.load_mode)
        ap.error(
            f"--stage-config busbar_steps/busbar_extra/load_mode: tier {args.tier}"
            f"{' with --stage-order ' + args.stage_order if args.stage_order is not None else ''} "
            f"does not run the bus-bar stage (tiers: {loaded})"
        )
    try:
        rc, _report = _run_from_args(args, cfg)
    except DiagConfigError as e:
        ap.error(str(e))
    return rc


def _run_from_args(args: argparse.Namespace, cfg: dict | None) -> tuple[int, dict]:
    return run_diag(
        tier=args.tier,
        dry_run=args.dry_run,
        skip_reset=args.skip_reset,
        skip_tests=args.skip_tests,
        skip_triage=args.skip_triage,
        skip_eth_status=args.skip_eth_status,
        skip_qsfp_tests=args.skip_qsfp_tests,
        input_snapshot=args.input_snapshot,
        tt_smi_path=args.tt_smi_path,
        tt_metal_path=args.tt_metal_path,
        gddr_mbytes=args.gddr_mbytes,
        boots=args.boots,
        eth_expected_links=args.eth_expected_links,
        mgd=args.mgd,
        triage_dir=args.triage_dir,
        triage_gating=args.triage_gating,
        qsfp_tool_path=args.qsfp_tool_path,
        qsfp_descriptor=args.qsfp_descriptor,
        qsfp_gating=args.qsfp_gating,
        skip_sys_triage=args.skip_sys_triage,
        sys_triage_path=args.sys_triage_path,
        bmc_ip=args.bmc_ip,
        bmc_user=args.bmc_user,
        bmc_password=args.bmc_password,
        hsc_clear=args.hsc_clear,
        stage_order=args.stage_order,
        reset_gate=args.reset_gate,
        hook=args.hook,
        stage_config=cfg,
        skip_erisc_debug=args.skip_erisc_debug,
        erisc_elf_dir=args.erisc_elf_dir,
        output=args.output,
        snapshot_out=args.snapshot_out,
        record_telemetry=not args.no_telemetry_record,
        telemetry_sources=args.telemetry_source,
        telemetry_lease_ms=args.telemetry_lease,
    )


if __name__ == "__main__":
    sys.exit(main())
