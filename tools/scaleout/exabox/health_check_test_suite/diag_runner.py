#!/usr/bin/env python3

# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Blackhole Galaxy system diagnostic tool (DRAFT).

Orchestrates: tt-smi snapshot validation, direct FW-telemetry-table reads,
reset stability loop, tt-metal deployment-test gtest invocation, the kmd_triage
first-step tools, the tt-triage ETH status read, the QSFP tests and the
sys-triage bundle where the host has the package, and the ERISC debug dump.
 Emits a single JSON pass/fail report.

This file holds the CLI and the order the phases run in. What each tier runs is
in tiers.py; the phases themselves are in diag/.

Run via run_diag.sh which sets TT_METAL_HOME / PYTHONPATH / LD_LIBRARY_PATH.
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import signal
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

# Run as a script this directory is already sys.path[0], but run_diag() is also a
# programmatic entry point, and a caller that loads this file by path need not
# have put the suite directory on the path for diag/ and tiers.py to import.
_SUITE_DIR = str(Path(__file__).resolve().parent)
if _SUITE_DIR not in sys.path:
    sys.path.insert(0, _SUITE_DIR)

from diag.aer import AerWindow, check_aer, read_aer  # noqa: E402
from diag.busbar import BUSBAR_HANG, BUSBAR_LINK_FAULT, run_busbar, sel_power_lines  # noqa: E402
from diag.captures import (  # noqa: E402
    CAPTURE_FINDING,
    EVENTS,
    PSU_AC_LOST,
    SEL_THERMAL,
    Bmc as CaptureBmc,
    add_args,
    capture_events,
    check_psu_ac,
    check_sel_thermal,
    run_event,
)
from diag.common import call_hook, default_tt_metal_path, log, print_phase_line, print_phase_summary  # noqa: E402
from diag.device_tests import DIDT_RUNNERS, run_tests  # noqa: E402
from diag.end_open import END_FABRIC, run_end_open  # noqa: E402
from diag.erisc_debug import DEFAULT_ERISC_ELF_DIR, run_erisc_debug  # noqa: E402
from diag.eth_status import run_eth_status  # noqa: E402
from diag.firmware import firmware_check  # noqa: E402
from diag.eth_summary import SUMMARY_FILE, render_eth_summary  # noqa: E402
from diag.hsc import judge_hsc, read_hsc_status  # noqa: E402
from diag.links import PAIR_S, SWEEP_S, SweepSkipped, name_chips, run_links  # noqa: E402
from diag.model import FAIL, PASS, SETUP_ERROR, SKIP, WARN, Check, Phase  # noqa: E402
from diag.qsfp import QSFP_TOOL_BIN, run_qsfp_tests  # noqa: E402
from diag import common, resets  # noqa: E402
from diag.resets import (  # noqa: E402
    RESET_FLAGS,
    fold_post_reset_snapshots,
    recount_chips,
    reset_loop,
    run_post_test_reset,
)
from diag.retest import run_retest  # noqa: E402
from diag.sensors import Bmc, check_tray_power, latch_keep, read_power  # noqa: E402
from diag.snapshot import (  # noqa: E402
    DEFAULT_TT_SMI_PROVISIONED,
    collect_fru_info,
    detect_tt_smi_version,
    resolve_tt_smi,
    take_snapshot,
)
from diag.snapshot_checks import pcie_enum_check, validate_snapshot  # noqa: E402
from diag.sys_triage import SYS_TRIAGE_BIN, run_sys_triage  # noqa: E402
from diag.triage import TRIAGE_DIR_ENV, TRIAGE_SUBDIR, default_triage_dir, run_triage  # noqa: E402
from diag.verdict import attribute_causes, verdict_lines  # noqa: E402
from tiers import (  # noqa: E402
    default_steps,
    DEPRECATED_TIER_ALIASES,
    SMOKE_S,
    STEPS,
    TIERS,
    select_stages,
    select_tests,
    smoke_cut,
    stage_config,
)


# The bus-bar parts' knobs as options (the former galaxy-load options): option, busbar_parts knob, type, what it sets.
BUSBAR_CLI_KNOBS = (
    ("--heavy-s", "heavy_s", int, "seconds of DIDT ops"),
    ("--heavy-n", "heavy_n", int, "heavy ops per launch"),
    ("--heavy-x-s", "x_s", int, "seconds at the end that also run the extra DIDT ops"),
    ("--burst-gap-ms", "gap_ms", int, "pause after each burst of heavy ops, ms"),
    ("--trays", "trays", str, "load only these trays, 1-4 comma-separated"),
    ("--heavy-ops", "ops", str, "the DIDT ops of the heavy part, comma-separated"),
    ("--heavy-x-ops", "x_ops", str, "the extra DIDT ops of the heavy part's last seconds, comma-separated"),
    ("--mm-throttle", "mm_throttle", int, "matmul di/dt throttle, TT_MM_THROTTLE_PERF 1-5"),
)


def _cli_knobs(args) -> dict:
    return {k: getattr(args, k) for _, k, _, _ in BUSBAR_CLI_KNOBS if getattr(args, k, None) is not None}


def _with_cli_knobs(args, chosen) -> str:
    """The stage config text with the bus-bar knob options applied: to the caller's busbar_parts when it names one,
    else to the parts inside the tier's own bus-bar steps. They need a tier with a bus-bar load and no busbar_steps
    of the caller's."""
    cfg = json.loads(args.stage_config.read_text()) if args.stage_config else {}
    knobs = _cli_knobs(args)
    if knobs:
        if not chosen.load_mode or "busbar_steps" in cfg:
            raise ValueError(
                f"{', '.join(o for o, k, _, _ in BUSBAR_CLI_KNOBS if k in knobs)}: need a tier with a bus-bar load and no busbar_steps"
            )
        if bp := cfg.get("busbar_parts"):
            cfg["busbar_parts"] = {**({"mode": bp} if isinstance(bp, str) else bp), **knobs}
        else:
            cfg["busbar_steps"] = [
                {**s._asdict(), "argv": list(s.argv)} for s in default_steps(chosen.load_mode, **knobs)
            ]
    return json.dumps(cfg)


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
            "and the cabling checks say so rather than reporting coverage they don't have."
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
        "--tests",
        help="Run only the named tests of the tier (comma-separated): a test name, or a bus-bar step as busbar_<step> "
        f"(e.g. busbar_burst1, busbar_chunk1m; busbar_{STEPS[0]}, busbar_{STEPS[-1]}), or 'busbar' for all of them. "
        "Like --stage-order, but by test name; the tier's own stage order still runs.",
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
        "diag.common.HOOK_EVENTS: stage-start and stage-end around each stage, before, load and after for "
        "the bus-bar steps (before rc 1 skips a step; no hook: a hook load, power_virus or hook:<name>, is a "
        "SKIP), after at a reset that leaves chips missing.",
    )
    ap.add_argument(
        "--stage-config",
        type=Path,
        metavar="FILE",
        help="A JSON object of the caller's knobs, each optional (HEALTH_CHECK.md, Stage config).",
    )
    for opt, knob, typ, what in BUSBAR_CLI_KNOBS:
        ap.add_argument(
            opt, dest=knob, type=typ, metavar="V", help=f"The bus-bar parts' {what} (busbar_parts knob {knob})."
        )
    ap.add_argument("--output", type=Path, default=Path("diag_report.json"))
    ap.add_argument("--snapshot-out", type=Path, default=Path("/tmp/diag_snapshot.json"))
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


def _finish(report: dict, phase: Phase, t0: float, *, summary: bool, all_skip_stays_skip: bool = False) -> None:
    """Time, roll up, record and print a phase.

    ``summary`` prints the grouped per-check summary; without it the phase gets
    one rollup line, for phases that print their own per-step lines as they run.
    ``all_skip_stays_skip`` keeps a phase that only skipped at SKIP rather than
    rolling it up to PASS, for the optional-tool phases where no reading at all
    must not read as a clean one.
    """
    phase.duration_s = time.time() - t0
    if not all_skip_stays_skip or any(c.status != SKIP for c in phase.checks):
        phase.rollup()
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
        bad = [c for c in p["checks"] if c["status"] in (WARN, FAIL)]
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


def end_delay(cfg: dict, dry_run: bool) -> None:
    """The end stage's wait after its tt-smi -glx_reset (--stage-config end_delay_s), before the tray power read."""
    if cfg.get("end_delay_s"):
        log(f"end: waiting {cfg['end_delay_s']} s after the reset (end_delay_s)" + (" (dry)" if dry_run else ""))
        time.sleep(0 if dry_run else cfg["end_delay_s"])


def stage_captures(output_dir: Path, cfg: dict, lines: list[str]) -> Callable[[str, str, str], None]:
    """common.CAPTURE for a run: captures.run_event per event into <output_dir>/captures, its findings onto lines. One
    route (and one ``sudo -n -l`` answer) serves the run; the event 'run-start' writes the run-start record, with
    CLEAR_FAULTS once per HSC when cfg ``start_clear_faults``. Every event is captured here, once per call_hook. Each
    line also goes to <output_dir>/captures/findings.live as ``event<TAB>step<TAB>line``, when it is found."""
    ap = argparse.ArgumentParser()
    add_args(ap)
    args = ap.parse_args(
        [
            *(["--i2c-lock", cfg["i2c_lock"]] if cfg.get("i2c_lock") else []),
            *(["--hsc-clear"] if cfg.get("start_clear_faults") else []),
            *(["--ipmitool", cfg["ipmitool"]] if cfg.get("ipmitool") else []),
            *(["--site-data", cfg["site_data"]] if cfg.get("site_data") else []),
            *(["--brick-mux"] if cfg.get("brick_mux") else []),
            *(["--cpld-dump", cfg["cpld_dump"]] if cfg.get("cpld_dump") else []),
        ]
    )
    for stale in ("state.json", "findings.live", "peaks.live"):  # a new run, not the last one's baselines and findings
        (output_dir / "captures" / stale).unlink(missing_ok=True)

    bmc = CaptureBmc(args.ipmitool, args.i2c_lock)

    def capture(event: str, step: str, status: str) -> None:
        if event in (*EVENTS, "run-start"):
            try:
                new = run_event(event, step, status, output_dir, args, bmc)
            except Exception as e:  # a capture never ends the run it watches
                new = [f"capture {event} {step} failed: {e!r}"]
            lines.extend(new)
            live = output_dir / "captures" / "findings.live"  # written as found: a killed run keeps them
            if new:
                with suppress(OSError), live.open("a", encoding="utf-8") as f:
                    f.writelines(f"{event}\t{step}\t{ln}\n" for ln in new)

    return capture


def _clears_capture(fn):
    """The run's captures end with it, even when it raises: a later run_diag in the process starts with none."""

    @functools.wraps(fn)
    def run(*a, **kw):
        try:
            return fn(*a, **kw)
        finally:
            common.CAPTURE = None

    return run


def overall_status(report: dict) -> str:
    """FAIL, else WARN, else PASS over the phases that gate. A stage that could not run (a setup error, a SKIP) is
    never a PASS."""
    gating = [p for p in report["phases"].values() if p.get("gates", True)]
    if FAIL in [p["status"] for p in gating]:
        return FAIL
    setup = any((c.get("data") or {}).get(SETUP_ERROR) for p in gating for c in p["checks"])
    return WARN if setup or WARN in [p["status"] for p in gating] else PASS


@_clears_capture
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
    tests: str | None = None,
    reset_gate: str | None = None,
    hook: str | None = None,
    stage_config: dict | None = None,
    skip_erisc_debug: bool = False,
    erisc_elf_dir: Path = DEFAULT_ERISC_ELF_DIR,
    output: Path = Path("diag_report.json"),
    snapshot_out: Path = Path("/tmp/diag_snapshot.json"),
) -> tuple[int, dict]:
    """Run the full pipeline (snapshot → resets → tests → retest → bus-bar → links → triage → ETH status → QSFP tests
    → sys-triage → ERISC debug → AER).

    Programmatic entry point equivalent to the CLI: writes the JSON report to
    *output* (gtest logs to ``<output_dir>/logs/``) and returns
    ``(exit_code, report_dict)``. ``exit_code`` is ``1`` on FAIL, else ``0`` —
    identical to the process exit code produced by ``main()``.
    """
    if tier in DEPRECATED_TIER_ALIASES:
        log(f"WARNING: tier '{tier}' is deprecated, running '{DEPRECATED_TIER_ALIASES[tier]}' instead")
        tier = DEPRECATED_TIER_ALIASES[tier]
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of: {', '.join(TIERS)}")
    plan = TIERS[tier]
    busbar_steps: tuple | None = None  # --tests: the bus-bar steps to run, None keeps the mode's own
    if tests is not None:
        own = (stage_config or {}).get("busbar_steps")
        plan, picked = select_tests(plan, tests, own)
        if picked:
            full = own or default_steps(plan.load_mode)
            busbar_steps = tuple(s for s in full if s.name in picked)
        log(f"--tests: running {', '.join(plan.tests) or 'no tests'}")
    if stage_order is not None:
        plan = select_stages(plan, stage_order)
        log(f"--stage-order: running {stage_order}")
    if tt_metal_path is None:
        tt_metal_path = default_tt_metal_path()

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
    common.CAPTURE = None if dry_run else stage_captures(output_dir, cfg, capture_lines)

    # The BMC reads before the first stage overlap the snapshot and each other where they can: the SEL (PSU AC loss
    # counts only records added after it) and the FRU read freely; the trays' power (before anything loads or resets
    # them: an under-voltage latch already set is told apart from one this run set; the bricks matter after the load) and
    # the HSC run-start record take the one I2C lock, so they follow each other in one worker (the record first). _start joins them
    # before the first load or reset, which would mask what they read.
    fru_phase = Phase(name="snapshot")

    def _locked_reads() -> dict:
        common.capture("run-start", "-", "-")  # first: the power read below is the baseline after any clear
        return read_power(bmc, bricks=False)

    pool = ThreadPoolExecutor(3)
    sel_read, fru_read, power_read = (
        pool.submit(sel_power_lines, dry_run),
        pool.submit(collect_fru_info, fru_phase, dry_run),
        pool.submit(_locked_reads),
    )
    pool.shutdown(wait=False)
    report = {
        "tool_version": "0.3.0-draft",
        "tier": tier,
        "host": socket.gethostname(),
        "started_utc": started.isoformat(),
        "dry_run": dry_run,
        "tt_smi_version": None,
        "detected_board_rev": None,
        "phases": {},
    }

    # Phase 1: snapshot
    snap_phase = Phase(name="snapshot")
    t0 = time.time()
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
        snap_phase.add(Check(name="snapshot_capture", status=FAIL, details=repr(e)))
    # Host FRU inventory (BMC identity: part numbers, serials, mfg dates) —
    # store-only forensics alongside the chip-level snapshot checks; runs even
    # when the tt-smi snapshot itself failed.
    fru_read.result()
    snap_phase.checks.extend(fru_phase.checks)
    _finish(report, snap_phase, t0, summary=True)

    # Where every phase drops its raw tool output. Derived once: the reset
    # and gtest phases both write here, and collect_run_artifacts() attaches
    # whatever it finds, so a phase that writes elsewhere silently loses its
    # logs off the ticket.
    logs_dir = output_dir / "logs"
    resets.KNOWN_DROPPED.clear()
    resets.KNOWN_DROPPED.update([cfg["known_dropped_tray"]] if cfg.get("known_dropped_tray") else [])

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
            lambda: run_eth_status(tt_metal_path, p, dry_run, logs_dir / p.name, interval_s=5),
        )
        p.duration_s = time.time() - t
        if any(c.status != SKIP for c in p.checks):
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
    t0 = time.time()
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
    # reset_loop prints its own per-reset lines as they run; rollup line only.
    _finish(report, reset_phase, t0, summary=False, all_skip_stays_skip=True)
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

    # Phase 3: the tests, in the tier's order: gtests and pytests, then the DIDT runner. Inside the AER window.
    test_phase = Phase(name="tests")

    t0 = time.time()
    if plan.firmware_reads and not skip_tests and not dry_run:  # reads only, before the load
        _guarded(test_phase, "firmware_reads", WARN, lambda: test_phase.add(firmware_check(logs_dir / "firmware")))
    if skip_tests:
        test_phase.add(Check(name="tests", status=SKIP, details="--skip-tests"))
    elif not plan.tests and not plan.firmware_reads:
        test_phase.add(Check(name="tests", status=SKIP, details=f"no tests for tier '{tier}'", ip="other"))
    else:
        _start("tests")
        # Around the tests: the tray HSCs' input-voltage flags are read before and
        # after, and the chips are recounted after, with a fresh snapshot that
        # runs even under --skip-reset (a weak bus bar often drops a chip or
        # latches a flag without failing the test that sagged it). Not on an
        # input snapshot or a dry run: no live hardware to read.
        live = not (input_snapshot or dry_run)
        hsc_before = read_hsc_status() if live else None
        device_tests = [t for t in plan.tests if t not in DIDT_RUNNERS]
        didt = [t for t in plan.tests if t in DIDT_RUNNERS]
        if device_tests:  # none when --tests picks only the DIDT runner
            _guarded(
                test_phase,
                "tests",
                FAIL,
                lambda: run_tests(tt_metal_path, device_tests, test_phase, dry_run, logs_dir),
            )
        if didt:
            # The runner resets the galaxy before each of its attempts: aer_reset() keeps those resets, and the AER
            # errors they cause, out of the window. --skip-reset skips the runner, so no reset runs.
            def run_didt() -> None:
                run_tests(tt_metal_path, didt, test_phase, dry_run, logs_dir, skip_reset=skip_reset)

            _guarded(test_phase, "tests", FAIL, run_didt if skip_reset else lambda: aer_reset(run_didt))
        if live:
            _guarded(test_phase, "hsc_input_status", WARN, lambda: judge_hsc(hsc_before, read_hsc_status(), test_phase))

            after_out = snapshot_out.with_name(f"{snapshot_out.stem}_after_tests.json")
            test_phase.add(recount_after_tests(lambda: take_snapshot(resolve_tt_smi(tt_smi_path), after_out)))
    # tests phase prints its own per-test lines as they run — no inline summary.
    _finish(report, test_phase, t0, summary=False)
    _end("tests", test_phase)

    # Phase 3b: retest (test -> reset -> test) for boot-dependent faults.
    if plan.retest:
        retest_phase = Phase(name="retest")
        t0 = time.time()
        if skip_tests or skip_reset:
            retest_phase.add(
                Check(name="retest", status=SKIP, details="--skip-tests" if skip_tests else "--skip-reset", ip="other")
            )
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
                    boots=dict(plan.retest_boots),
                    around_reset=aer_reset,
                )
                # In round order: normalize_health_report() judges the run on the last.
                for snap_phase in snap_phases:
                    report["phases"][snap_phase.name] = asdict(snap_phase)

            _guarded(retest_phase, "retest", FAIL, _retest)
        _finish(report, retest_phase, t0, summary=False, all_skip_stays_skip=True)

    # Phase 3b': the bus-bar stage (diag/busbar.py): the tier's load steps with the trays' HSCs polled.
    busbar_phase = None
    if plan.load_mode:
        busbar_phase = Phase(name="busbar")
        t0 = time.time()
        if skip_tests:
            busbar_phase.add(Check(name="busbar", status=SKIP, details="--skip-tests"))
        else:
            _start("busbar")
            steps = (
                busbar_steps if busbar_steps is not None else cfg.get("busbar_steps") or default_steps(plan.load_mode)
            )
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
        _finish(report, busbar_phase, t0, summary=True, all_skip_stays_skip=True)
        _end("busbar", busbar_phase)

    # Phase 3b'': the links stage (diag/links.py): the pair test, and the sweep after a link fault.
    if plan.links:
        links_phase = Phase(name="links")
        t0 = time.time()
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
                ),
            )
        _finish(report, links_phase, t0, summary=True, all_skip_stays_skip=True)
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
        t0 = time.time()
        _start("end")
        if post_test_plan:
            aer_reset(
                lambda: run_post_test_reset(tt_smi_path, post_test_plan, post_reset_phase, dry_run, reset_gate, hook)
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
        _finish(report, post_reset_phase, t0, summary=False, all_skip_stays_skip=True)
        _end("end", post_reset_phase)

    # Phase 4b: the trays' power after the load and the resets, judged against the
    # reads before them; its causes name why a chip went missing. The latches are
    # cleared only with --hsc-clear after a run that loaded the chips.
    power_phase = Phase(name="tray_power")
    t0 = time.time()
    loaded = bool(plan.tests or plan.load_mode) and not skip_tests
    keep = latch_keep(hsc_clear, loaded)
    power_causes: dict = {}

    def _power() -> None:
        power_causes.update(check_tray_power(power_phase, bmc, power_read.result(), keep))

    _guarded(power_phase, "tray_power", WARN, _power)
    _finish(report, power_phase, t0, summary=True, all_skip_stays_skip=True)

    # Phase 5: triage tools, from tools/scaleout/kmd_triage in this repo.
    triage_phase = Phase(name="triage")
    t0 = time.time()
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
    t0 = time.time()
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
            lambda: run_eth_status(tt_metal_path, eth_phase, dry_run, logs_dir),
        )
    _finish(report, eth_phase, t0, summary=True, all_skip_stays_skip=True)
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
    t0 = time.time()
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
    _finish(report, qsfp_phase, t0, summary=True, all_skip_stays_skip=True)

    # The stage captures' findings, the SEL and the kernel log since the run began:
    # evidence for the verdict rather than findings, so the phase never votes.
    captures_phase = Phase(name="captures", gates=False)
    t0 = time.time()
    for line in capture_lines:
        captures_phase.add(Check(name=CAPTURE_FINDING, status=WARN, details=line, ip="other"))
    _guarded(captures_phase, "captures", SKIP, lambda: capture_events(captures_phase, dry_run, logs_dir, started))
    _finish(report, captures_phase, t0, summary=True, all_skip_stays_skip=True)
    # A PSU that lost AC during the run gates: the run's loads ran on a short feed.
    psu_phase = Phase(name="psu_ac")
    _guarded(psu_phase, PSU_AC_LOST, SKIP, lambda: check_psu_ac(psu_phase, sel_read.result(), sel_power_lines(dry_run)))
    _guarded(psu_phase, SEL_THERMAL, SKIP, lambda: check_sel_thermal(psu_phase, started, dry_run))
    _finish(report, psu_phase, time.time(), summary=True, all_skip_stays_skip=True)

    # Phase 8: the sys-triage bundle, when the host has the package. After the
    # QSFP tests for the same reason they follow triage: it opens every chip
    # (tt-smi -s, tt-fw-terminal, the reset-unit scratch reads), so nothing may
    # run beside it. Forensics for a person rather than findings, so it never
    # votes.
    sys_triage_phase = Phase(name="sys_triage", gates=False)
    t0 = time.time()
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
    _finish(report, sys_triage_phase, t0, summary=True, all_skip_stays_skip=True)

    # Phase 9: the ERISC debug dump. After every phase that drives the unit,
    # because it opens every chip and because what it records is the state
    # everything above left, failed tests included. It reads and never halts the
    # cores. Forensics, so it never votes.
    erisc_phase = Phase(name="erisc_debug", gates=False)
    t0 = time.time()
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
    _finish(report, erisc_phase, t0, summary=True, all_skip_stays_skip=True)

    # Phase 10: the AER errors over the run, on a tier with aer_diff. Last, so the window spans every phase that
    # opens the chips, the ERISC debug dump included, and whatever was skipped. It reads only host sysfs. Left out
    # of the report when there is no window (dry run). Holds pcie_aer_diff as well (Phase 3c).
    if aer and aer_phase:  # the same phase as pcie_aer_diff above, which was read before the post-test reset
        t0 = time.time()
        _guarded(aer_phase, "pcie_aer_delta", WARN, lambda: aer_phase.add(aer.check()))
        _finish(report, aer_phase, t0, summary=True, all_skip_stays_skip=True)

    ended = datetime.now(timezone.utc)
    report["ended_utc"] = ended.isoformat()
    report["total_duration_s"] = (ended - started).total_seconds()
    # Only phases that gate reach the verdict. A non-gating phase still rolls up
    # and still prints, so its findings are as visible as anyone else's — it
    # simply has no vote, which is the one honest way to carry a tool whose
    # findings are worth recording before they are worth acting on.
    report["overall_status"] = overall_status(report)

    attribute_causes(report, power_causes)
    report["verdict"] = verdict_lines(report, sorted(resets.KNOWN_DROPPED))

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
        cfg = stage_config(_with_cli_knobs(args, chosen)) if args.stage_config or _cli_knobs(args) else None
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if args.stage_order is not None:
        try:
            chosen = select_stages(chosen, args.stage_order)
        except ValueError as e:
            ap.error(str(e))
    if args.tests is not None:
        if args.stage_order is not None:
            ap.error("--tests and --stage-order both pick the tests: give one")
        try:
            chosen, _ = select_tests(chosen, args.tests, (cfg or {}).get("busbar_steps"))
        except ValueError as e:
            ap.error(str(e))
    if cfg and "busbar_steps" in cfg and not chosen.load_mode:  # a load that would silently not run
        loaded = ", ".join(n for n, t in TIERS.items() if t.load_mode)
        ap.error(
            f"--stage-config busbar_steps/busbar_parts: tier {args.tier}"
            f"{' with --tests ' + args.tests if args.tests is not None else ''}"
            f"{' with --stage-order ' + args.stage_order if args.stage_order is not None else ''} "
            f"does not run the bus-bar stage (tiers: {loaded})"
        )
    rc, _report = run_diag(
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
        tests=args.tests,
        reset_gate=args.reset_gate,
        hook=args.hook,
        stage_config=cfg,
        skip_erisc_debug=args.skip_erisc_debug,
        erisc_elf_dir=args.erisc_elf_dir,
        output=args.output,
        snapshot_out=args.snapshot_out,
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
