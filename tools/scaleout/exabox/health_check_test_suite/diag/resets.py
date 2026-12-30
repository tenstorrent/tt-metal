# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Phase 2 (pre-test reset stability loop) and phase 4 (post-test reset)."""
from __future__ import annotations

import os
import shlex
import subprocess
import time
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Sequence

from . import telemetry_record
from .common import emit_result, emit_running, log, print_phase_summary, run, run_with_timeout
from .eth_status import read_pcie_functions
from .galaxy import EXPECTED_BDFS, EXPECTED_CHIP_COUNT, format_bdf, parse_bdf_physical
from .hooks import call_hook, capture
from .model import FAIL, PASS, SKIP, WARN, Check, Phase
from .snapshot import resolve_tt_smi, take_snapshot
from .sudo import root_cmd, sudo_allows, sudo_allows_ipmi_reset_step
from .snapshot_checks import PCIE_ENUM_COUNT, pcie_enum_check, validate_snapshot

# The tt-smi flags a tier's reset plan may name. Only the Galaxy reset: `tt-smi -r`
# is not used on Galaxy units, it can leave chips that re-enumerate but read
# 0xffffffff until a -glx_reset.
RESET_FLAGS = ("-glx_reset",)
# Check names this module emits; RESET and RECOUNT are prefixes.
RESET, RECOUNT = "reset_", "recount_"
POST_TEST_RESET_OK, POST_RESET_STATE_STABLE = "post_test_reset_ok", "post_reset_state_stable"


def chip_root_ports(sys_root: Path = Path("/sys")) -> dict[str, str]:
    """Each chip's PCIe root port, by chip BDF. Read before a reset: a chip the
    reset drops leaves sysfs, and with it the only record of its root port."""
    devices = (sys_root / "devices").resolve()
    ports = {}
    for f in read_pcie_functions(sys_root):
        try:
            parts = (sys_root / "bus" / "pci" / "devices" / f.bdf).resolve().relative_to(devices).parts
        except ValueError:
            continue
        # ("pci0000:40", "0000:40:01.1", ..., "0000:41:00.0"): the root port is second.
        if len(parts) >= 3:
            ports[f.bdf] = parts[1]
    return ports


def rescan_root_ports(ports: set[str], sys_root: Path = Path("/sys")) -> list[str]:
    """Rescan each root port, or the whole bus when none is known, so a chip that
    came back from the reset is enumerated again. Without root each write goes through
    ``sudo -n tee`` when sudo allows it. Returns what could not be rescanned, ports
    left unwritten as one line, not one per port."""
    targets = [sys_root / "bus" / "pci" / "devices" / p / "rescan" for p in sorted(ports)]
    errors, denied, sudo_err = [], 0, ""
    for target in targets or [sys_root / "bus" / "pci" / "rescan"]:
        try:
            target.write_text("1")
            continue
        except PermissionError:
            pass
        except OSError as e:
            errors.append(f"rescan failed: {target}: {e.strerror or e}")
            continue
        cmd = None if sudo_err else root_cmd(["tee", str(target)])[0]
        if cmd and cmd[0] == "sudo":  # the first sudo failure ends the sudo tries
            try:
                rc, _, err, _ = run_with_timeout(cmd, 30, input="1")
            except OSError as e:
                rc, err = 1, str(e)
            if rc == 0:
                continue
            sudo_err = "timed out" if rc == 124 else (err.strip().splitlines() or [f"rc {rc}"])[-1]
        denied += 1
    if denied:
        why = f", sudo -n tee: {sudo_err}" if sudo_err else ""
        errors.insert(0, f"root-port rescan needs root ({denied} port(s) skipped{why})")
    return errors


# Trays declared down (--stage-config known_dropped_tray): their chips are not counted missing.
KNOWN_DROPPED: set[int] = set()
RESET_TIMEOUT_S = 900  # far above a healthy -glx_reset's time
REFUSED = "reset cannot run: "  # the details of a reset the gate refused, before its reason


def answering_bdfs(sys_root: Path = Path("/sys")) -> list[str]:
    """The BDFs of the chips on PCIe that answer."""
    return sorted({f.bdf for f in read_pcie_functions(sys_root) if not f.unverified and not f.dropped})


def recount_check(name: str, bdfs: list[str] | None) -> Check:
    """The chip recount after a reset, from the PCIe listing: how many of the 32 are back, each missing one by BDF, tray
    and ASIC. *bdfs* None means the listing failed."""
    if bdfs is None:
        return Check(name=name, status=FAIL, details="chips could not be listed (lspci failed)", ip="pcie")
    return pcie_enum_check([{"board_info": {"bus_id": b}} for b in bdfs], name)


def recount_chips(sys_root: Path = Path("/sys")) -> tuple[int, list[str]]:
    """Chips on PCIe that answer, and the expected BDFs missing (not a KNOWN_DROPPED tray's), named by tray and ASIC."""
    answering = set(answering_bdfs(sys_root))
    expected = [b for b in EXPECTED_BDFS if parse_bdf_physical(b)[0] not in KNOWN_DROPPED]
    return len(answering), [format_bdf(b) for b in expected if b not in answering]


def reset_gate(cmd: str | None, tt_smi: str, flag: str) -> str:
    """Why the --reset-gate command refuses a reset now (its last output line), or "" when it allows it. With no gate command,
    a reset needs root or a sudo rule for tt-smi or its IPMI step (a rootless glx_reset resets the chips, then fails at that
    step and leaves them unmappable)."""
    if not cmd:
        if root_cmd([tt_smi, flag])[0] or sudo_allows_ipmi_reset_step():
            return ""
        return f"not root, and sudo -n -l lists no ALL, {Path(tt_smi).name} or ipmitool raw 0x30 0x8B"
    try:
        rc, out, err, _ = run_with_timeout(shlex.split(cmd), 300)
    except OSError as e:
        return f"reset gate did not run: {e}"
    last = (out + err).strip().splitlines()
    return "" if rc == 0 else f"reset gate: {last[-1] if last else f'rc {rc}'}"


def _run_reset(cmd: list[str], log_path: Path | None, dry_run: bool) -> subprocess.CompletedProcess:
    """Run one reset, its stdout and stderr written to *log_path* as they come: a reset that hangs or is cut leaves what
    it printed. A log that cannot be written is reported and costs nothing else."""
    # Unbuffered, or a killed tt-smi takes its last lines with it. sudo drops the variable, so it is set behind sudo where
    # the rules allow env; under a rule for tt-smi alone the last lines can still be lost.
    unbuffered = ["env", "PYTHONUNBUFFERED=1"]
    if cmd[0] == "sudo" and sudo_allows([*unbuffered, *cmd[2:]]):
        cmd = ["sudo", "-n", *unbuffered, *cmd[2:]]
    # A hung reset raises: the stage's crash, a FAIL.
    kw = {"text": True, "timeout": RESET_TIMEOUT_S, "env": {**os.environ, "PYTHONUNBUFFERED": "1"}}
    if log_path is None or dry_run:
        return run(cmd, dry_run=dry_run, capture_output=True, **kw)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"$ {shlex.join(cmd)}\n")
        f = log_path.open("a+", errors="replace")
        # tee, not the file itself: when the disk fills, tee reports it and reads on, where tt-smi's own print would fail
        # and end the reset half done. Its own session: it outlives a killed runner, so tt-smi's pipe stays open.
        # Python ignores SIGXFSZ, and restore_signals=False keeps that for tee: a file-size limit is a write error too.
        kw_tee = {"stdout": subprocess.DEVNULL, "start_new_session": True, "restore_signals": False}
        tee = subprocess.Popen(["tee", "-a", str(log_path)], stdin=subprocess.PIPE, **kw_tee)
    except OSError as e:
        log(f"  could not write {log_path}: {e!r}")
        return run(cmd, capture_output=True, **kw)
    with f:
        start, t0, rc = f.seek(0, os.SEEK_END), time.time(), "none (cut or timed out)"
        try:
            cp = run(cmd, stdout=tee.stdin, stderr=subprocess.STDOUT, **kw)
            rc = cp.returncode
        finally:
            tee.stdin.close()
            with suppress(subprocess.TimeoutExpired):  # a child of a killed tt-smi can hold the pipe
                tee.wait(5)
            f.seek(start)
            out = f.read()
            with suppress(OSError):
                os.write(f.fileno(), f"\nrc={rc}  duration={time.time() - t0:.1f}s\n".encode())
    cp.stdout = out
    log(f"  log:  {log_path}")
    return cp


def reset_loop(
    tt_smi: str,
    plan: Sequence[str],
    phase: Phase,
    dry_run: bool,
    snapshot_out: Path | None = None,
    post_reset_phases: list | None = None,
    logs_dir: Path | None = None,
    sys_root: Path = Path("/sys"),
    gate: str | None = None,
    hook: str | None = None,
    after_reset: Callable[[str], None] | None = None,
    name: str | None = None,
) -> None:
    """Run each reset of the plan (the first one's check is *name* when given), then rescan the chips' root ports and recount
    the chips by BDF. Before each reset the *gate* command runs (a refusal skips
    it and the rest); chips still missing get a second reset, then the *hook*'s
    "after" event and one more recount. A reset that lost chips stays FAIL and
    ends the loop, even when the retry or the hook brings them back.

    If `snapshot_out` and `post_reset_phases` are provided, a fresh snapshot is
    taken + validated after each reset iteration, and appended to
    `post_reset_phases` as (name, Phase) pairs for the caller to splice into the
    report. `after_reset`, if given, runs after each reset's recount with the
    same label ("r1_glx_reset", ...), while every chip is still there.
    """

    def _post_reset_snapshot(label: str) -> None:
        if dry_run or snapshot_out is None or post_reset_phases is None:
            return
        sp = Phase(name=f"snapshot_after_{label}")
        telemetry_record.mark("snapshot", sp.name, edge="start")
        t0 = time.time()
        try:
            snap = take_snapshot(tt_smi, snapshot_out)
            validate_snapshot(snap, sp)
        except Exception as e:
            sp.error = repr(e)
            sp.add(Check(name="snapshot_capture", status=FAIL, details=repr(e), ip="other"))
        sp.duration_s = time.time() - t0
        sp.rollup()
        telemetry_record.mark("snapshot", sp.name, edge="end", status=sp.status)
        post_reset_phases.append((sp.name, sp))
        print_phase_summary(sp.name, asdict(sp))

    ports = set() if dry_run else set(chip_root_ports(sys_root).values())

    def _glx(check_name: str, flag: str) -> list[str] | None:
        """One reset as *check_name*, then the rescan and recount: the chips still missing, or None when the reset gate
        refused it (a SKIP that says why)."""
        why = "" if dry_run else reset_gate(gate, tt_smi, flag)
        if why:
            log(f"{check_name}: {REFUSED}{why}")
            phase.add(Check(name=check_name, status=SKIP, details=f"{REFUSED}{why}", ip="other"))
            return None
        capture("reset", check_name, "-")  # the HSC latches and AER before it; masks the reset's own VR falls
        emit_running(check_name)
        telemetry_record.mark("reset", check_name, edge="start", flag=flag)
        t0 = time.time()
        log_path = logs_dir / f"{check_name}.log" if logs_dir is not None else None
        cp = _run_reset(root_cmd([tt_smi, flag])[0] or [tt_smi, flag], log_path, dry_run)
        dt = time.time() - t0
        telemetry_record.mark("reset", check_name, edge="end", flag=flag, rc=cp.returncode)

        rescan_errors = [] if dry_run else rescan_root_ports(ports, sys_root)
        capture("reset", check_name, "done")
        post_count, missing = (EXPECTED_CHIP_COUNT, []) if dry_run else recount_chips(sys_root)
        status = PASS if (dry_run or (cp.returncode == 0 and not missing)) else FAIL
        emit_result(check_name, status, suffix=f"({dt:.1f}s, post_pcie={post_count})")

        # A failed reset is the one case where the console should say why
        # without the reader having to go and open the log.
        if status == FAIL and not dry_run:
            text = (cp.stderr or "").strip() or (cp.stdout or "").strip()
            for line in text.splitlines()[-5:]:
                log(f"  ! {line}")
            if missing:
                log(f"  ! missing after rescan: {', '.join(missing)}")
        details = f"flag={flag} rc={cp.returncode if not dry_run else '(dry)'} dur={dt:.1f}s post_pcie={post_count}"
        if missing:
            details += f" missing: {', '.join(missing)}"
        if rescan_errors:
            details += f" ({'; '.join(rescan_errors)})"
        phase.add(
            Check(
                name=check_name,
                status=status,
                details=details,
                data={
                    "flag": flag,
                    "rc": cp.returncode,
                    "duration_s": dt,
                    "post_pcie_count": post_count,
                    "rescan_errors": rescan_errors,
                    "stdout_tail": cp.stdout[-2000:] if cp.stdout else "",
                    "stderr_tail": cp.stderr[-2000:] if cp.stderr else "",
                },
                ip="other",
                parts=missing,
            )
        )
        return missing

    for i, flag in enumerate(plan):
        check_name = name if name and i == 0 else f"{RESET}{i+1}_{flag.lstrip('-')}"
        missing = _glx(check_name, flag)
        if missing is None:
            break
        retried = bool(missing)
        if missing:  # a second round for chips still missing
            missing = _glx(f"{check_name}_round2", flag)
            if missing is None:
                break
        if missing:  # still missing: the hook's turn (a caller's site power cycle), then one more rescan and recount
            outdir = (logs_dir or Path(".")) / check_name
            rc = call_hook(hook, "after", check_name, FAIL, outdir, dry_run)
            if hook and not dry_run:
                rescan_root_ports(ports, sys_root)
                _, missing = recount_chips(sys_root)
                said = f"after the hook (rc {rc}): " + (
                    f"still missing {', '.join(missing)}" if missing else "all back"
                )
                rc_check = recount_check(f"{RECOUNT}{check_name}", answering_bdfs(sys_root))  # the data, per chip
                rc_check.status, rc_check.details = (
                    FAIL if missing else PASS,
                    said,
                )  # a KNOWN_DROPPED tray is not missing
                rc_check.parts = missing
                phase.add(rc_check)
        # Post-reset snapshot: validate the unit's state after this iteration.
        # Skipped on dry-run / offline.
        label = f"r{i+1}_{flag.lstrip('-')}"
        _post_reset_snapshot(label)
        # Bail if a reset broke enumeration — no point chasing the rest
        if retried:
            log(f"Reset {i+1} broke enumeration; stopping reset loop")
            break
        if after_reset is not None:
            after_reset(label)


def fold_post_reset_snapshots(report: dict, post_reset_phases: list[tuple[str, Phase]]) -> None:
    """Splice the reset loop's revalidation snapshots into ``report``.

    Dedupe per-reset snapshots: splice the differing phases into the report
    (matching intermediates are noise) but ALWAYS keep the final post-reset
    snapshot, even when it matches initial. normalize_health_report judges the
    fleet on the last snapshot_after_* phase (post[-1]); if the unit regressed
    on an early reset but recovered by the final one, dropping the (matching)
    final snapshot would strand the stale regression as post[-1] and falsely
    fail a node that actually came back healthy.

    Must run right after the reset_loop phase is stored, so the spliced phases
    land between it and the tests in the report's phase order.
    """
    if not post_reset_phases:
        return

    def _check_sig(checks: list, names: set) -> tuple:
        # Compare on (name, status) only. `details` and `data` carry
        # telemetry (temps, voltages, error counters) that fluctuates
        # between snapshots without being a status concern. Status
        # changes are the signal — a chip dropping out, GDDR un-training,
        # FW versions going inconsistent — those all flip a check's status.
        # A check softened on the read before any reset (data["after_reset"]) compares as what it is after one.
        return tuple(
            sorted(
                (c.get("name", ""), (c.get("data") or {}).get("after_reset", c.get("status", "")))
                for c in checks
                if c.get("name", "") in names
            )
        )

    # Only checks both snapshots ran are compared: a check the initial
    # snapshot alone ran (e.g. a SKIP for lack of sudo) is not a change; a
    # snapshot that shares none (its capture failed) is.
    initial = report["phases"]["snapshot"]["checks"]
    matched, differed = [], []
    for name, p in post_reset_phases:
        post = [asdict(c) for c in p.checks]
        both = {c.get("name", "") for c in initial} & {c.get("name", "") for c in post}
        same = both and _check_sig(post, both) == _check_sig(initial, both)
        (matched if same else differed).append((name, p))
    for name, p in differed:
        report["phases"][name] = asdict(p)
    # Preserve the actual final snapshot so the verdict reflects the true end
    # state. If it differed it is already spliced above (in chronological
    # order, so it stays post[-1]); if it matched initial, add it back here.
    final_name, final_phase = post_reset_phases[-1]
    if final_name not in report["phases"]:
        report["phases"][final_name] = asdict(final_phase)
    summary_status = PASS if not differed else WARN
    summary_details = f"{len(matched)}/{len(post_reset_phases)} post-reset snapshots matched initial" + (
        f"; {len(differed)} differed (see {', '.join(n for n,_ in differed)})" if differed else ""
    )
    summary = Check(name=POST_RESET_STATE_STABLE, status=summary_status, details=summary_details, ip="other")
    # The other way round from a chip lost on reset: the initial capture failed and every post-reset one read all
    # chips, so the reset brought back a chip that did not answer before it.
    before = [c for c in initial if c.get("name") == "snapshot_capture" and c.get("status") == FAIL]
    if before and not any(
        c.name in ("snapshot_capture", PCIE_ENUM_COUNT) and c.status == FAIL
        for _, p in post_reset_phases
        for c in p.checks
    ):
        summary.parts = sorted({part for c in before for part in c.get("parts") or []})
        unread = f"{', '.join(summary.parts)} did not answer before the reset" if summary.parts else "no chip named"
        summary.details = (
            f"initial snapshot failed ({unread}); all {len(post_reset_phases)} post-reset snapshots read every "
            "chip: glx_reset recovered it"
        )
        summary.cause = "PCIE/LINK" if summary.parts else "UNKNOWN"
        summary.data = {"recovered": True}
    report["phases"]["snapshot"]["checks"].append(asdict(summary))
    # Re-roll the initial snapshot phase status since we just appended a check.
    statuses = [c["status"] for c in report["phases"]["snapshot"]["checks"]]
    if FAIL in statuses:
        report["phases"]["snapshot"]["status"] = FAIL
    elif WARN in statuses:
        report["phases"]["snapshot"]["status"] = WARN
    elif statuses:
        report["phases"]["snapshot"]["status"] = PASS


def run_post_test_reset(
    tt_smi_path: str | None,
    plan: Sequence[str],
    phase: Phase,
    dry_run: bool,
    gate: str | None = None,
    hook: str | None = None,
    logs_dir: Path | None = None,
) -> None:
    """Reset the unit between the tests and the triage phase; its logs under *logs_dir*.

    Deliberately bare: reset_loop() is called without snapshot_out /
    post_reset_phases, so it takes no revalidation snapshot and stays out of
    fold_post_reset_snapshots(). A snapshot_after_* phase here would become
    post[-1], the one snapshot normalize_health_report() judges, and displace
    the snapshot taken before the tests.
    """
    try:
        tt_smi = resolve_tt_smi(tt_smi_path)
        reset_loop(tt_smi, plan, phase, dry_run, gate=gate, hook=hook, logs_dir=logs_dir)
    except Exception as e:
        phase.error = repr(e)
        phase.add(Check(name="post_test_reset", status=FAIL, details=repr(e), ip="other"))
    # reset_loop names every check reset_*, which report.py classifies as a
    # reset op and drops from the verdict. That is right for the pre-test
    # loop, where a bad reset still surfaces in the tests and the final
    # snapshot — but nothing runs after this one, so a reset that broke
    # enumeration here would leave no trace on the verdict. Restate the
    # outcome under a name that counts.
    add_reset_outcome(
        phase, POST_TEST_RESET_OK, f"unit healthy after {' '.join(plan)}", "post-test reset left the unit degraded"
    )


def add_reset_outcome(phase: Phase, name: str, ok_text: str, fail_prefix: str) -> str:
    """Restate *phase*'s reset checks as one check *name* that counts toward the verdict, and return its status:
    FAIL if any check failed, else SKIP if the reset gate refused a reset (its SKIP says why), else PASS."""
    broke = [c.name for c in phase.checks if c.status == FAIL]
    refused = next((c.details for c in phase.checks if c.status == SKIP), None)
    status, details = PASS, ok_text
    if broke:
        status, details = FAIL, f"{fail_prefix}: {', '.join(broke)}"
    elif refused:
        status, details = SKIP, f"did not run: {refused}"
    phase.add(Check(name=name, status=status, details=details, ip="other"))
    return status
