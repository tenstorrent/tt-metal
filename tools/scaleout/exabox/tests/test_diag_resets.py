#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""reset_loop on a fake sysfs: every reset is -glx_reset, followed by a rescan of
the root ports read before it and a recount of the chips by BDF."""

from __future__ import annotations

import contextlib
import functools
import io
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))

from diag import common, hooks, resets, snapshot, sudo  # noqa: E402
from diag.model import FAIL, PASS, SKIP, WARN, Check, Phase  # noqa: E402
from diag.verdict import verdict_lines  # noqa: E402


def root_port(bdf: str) -> str:
    return f"0000:{bdf[5]}0:0{bdf[6]}.1"


def fake_sysfs(root: Path) -> None:
    """The 32 chips, each behind its own root port."""
    for n, bdf in enumerate(resets.EXPECTED_BDFS):
        port = root / "devices" / f"pci0000:{bdf[5]}0" / root_port(bdf)
        chip = port / bdf
        chip.mkdir(parents=True)
        (chip / "vendor").write_text("0x1e52\n")
        (chip / "config").write_bytes(b"\x52\x1e\x40\xb1\x06\x00")
        (port / "rescan").write_text("")
        for dev in (port, chip):
            link = root / "bus" / "pci" / "devices" / dev.name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(dev)
        # the class entry an open-timeout device id resolves through: tenstorrent!N -> the chip
        cls = root / "class" / "tenstorrent" / f"tenstorrent!{n}"
        cls.mkdir(parents=True, exist_ok=True)
        (cls / "device").symlink_to(os.path.relpath(chip, cls))


def drop_tray(root: Path, tray_nibble: str) -> None:
    for bdf in resets.EXPECTED_BDFS:
        if bdf[5] == tray_nibble and (root / "bus" / "pci" / "devices" / bdf).is_symlink():
            shutil.rmtree((root / "bus" / "pci" / "devices" / bdf).resolve())
            (root / "bus" / "pci" / "devices" / bdf).unlink()


def script(path: Path, body: str) -> str:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return str(path)


class TestResetLoop(unittest.TestCase):
    def setUp(self):
        self.aux = Path(tempfile.mkdtemp())  # beside the fake sysfs, which some tests replace
        self.addCleanup(shutil.rmtree, self.aux)
        self.root = self.aux / "sysfs"
        fake_sysfs(self.root)
        self.calls = []
        euid = mock.patch.object(os, "geteuid", return_value=0)  # root unless a test says otherwise
        euid.start()
        self.addCleanup(euid.stop)

    def _stash(self) -> Path:
        """A copy of the fake sysfs to restore from."""
        return Path(shutil.copytree(self.root, self.aux / "copy", symlinks=True))

    def _fake_run(self, on_reset=None, rc=0):
        def fake_run(cmd, dry_run=False, **kw):
            self.calls.append(cmd)
            if on_reset:
                on_reset()
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

        return fake_run

    def _loop(self, plan, on_reset=None, rc=0, **kw) -> Phase:
        phase = Phase(name="reset_loop")
        with mock.patch.object(resets, "run", self._fake_run(on_reset, rc)), contextlib.redirect_stdout(io.StringIO()):
            resets.reset_loop("tt-smi", plan, phase, dry_run=False, sys_root=self.root, **kw)
        return phase

    def test_each_reset_and_hook_event_runs_the_captures(self):
        seen = []
        with mock.patch.object(hooks, "CAPTURE", lambda *a: seen.append((*a, len(self.calls)))):
            self._loop(("-glx_reset",))
            self.assertEqual(hooks.call_hook(None, "stage-end", "reset", PASS, self.root, True), 0)
        self.assertEqual((seen[0][0], *seen[0][2:]), ("reset", "-", 0), "captured before the reset ran")
        self.assertTrue(self.calls)
        self.assertEqual(seen[-1][:3], ("stage-end", "reset", PASS), "with no hook too")

    def test_after_reset_runs_after_each_reset_until_a_tray_is_lost(self):
        seen = []
        self._loop(("-glx_reset", "-glx_reset"), after_reset=seen.append)
        self._loop(("-glx_reset",), on_reset=lambda: drop_tray(self.root, "4"), after_reset=seen.append)
        self.assertEqual(seen, ["r1_glx_reset", "r2_glx_reset"])

    def test_every_chip_back_passes_and_every_root_port_is_rescanned(self):
        phase = self._loop(("-glx_reset", "-glx_reset"))
        self.assertEqual([c.status for c in phase.checks], [PASS, PASS])
        self.assertEqual(self.calls, [["tt-smi", "-glx_reset"]] * 2)
        rescans = {(p / "rescan").read_text() for p in (self.root / "bus" / "pci" / "devices").glob("0000:?0:0?.1")}
        self.assertEqual(rescans, {"1"})
        self.assertEqual([c.status for c in self._loop(("-glx_reset",), rc=1).checks], [FAIL])  # a failed reset

    def test_a_tray_lost_in_the_reset_is_named_and_stops_the_loop(self):
        phase = self._loop(("-glx_reset", "-glx_reset"), on_reset=lambda: drop_tray(self.root, "c"))
        check = phase.checks[0]
        self.assertEqual([c.name for c in phase.checks], ["reset_1_glx_reset", "reset_1_glx_reset_round2"])
        self.assertEqual(check.status, FAIL)
        self.assertEqual(check.data["post_pcie_count"], 24)
        self.assertEqual(len(check.parts), 8)
        self.assertIn("0000:c1:00.0 (UBB3/U1)", check.parts)
        self.assertIn("0000:c1:00.0 (UBB3/U1)", check.details)
        # The lost tray's root ports were read before the reset, so they are rescanned too.
        self.assertEqual((self.root / "devices" / "pci0000:c0" / "0000:c0:01.1" / "rescan").read_text(), "1")

    def test_a_rescan_that_cannot_run_is_noted_in_one_line(self):
        port = self.root / "devices" / "pci0000:40" / "0000:40:01.1"
        (port / "rescan").unlink()
        (port / "rescan").mkdir()
        (check,) = self._loop(("-glx_reset",)).checks
        self.assertEqual(check.status, PASS)
        self.assertIn("rescan failed", check.details)
        self.assertIn("0000:40:01.1", check.details)
        denied = mock.patch.object(Path, "write_text", side_effect=PermissionError(13, "Permission denied"))
        with denied, mock.patch.object(resets, "root_cmd", side_effect=lambda c: (None if c[0] == "tee" else c, "")):
            (check,) = self._loop(("-glx_reset",)).checks
        self.assertEqual(check.status, PASS)
        self.assertIn("(root-port rescan needs root (32 port(s) skipped))", check.details)
        self.assertNotIn("Permission denied", check.details)

    def test_without_root_the_rescan_goes_through_sudo_tee_and_stops_after_a_sudo_failure(self):
        denied = mock.patch.object(Path, "write_text", side_effect=PermissionError(13, "Permission denied"))
        sudo = mock.patch.object(
            resets, "root_cmd", side_effect=lambda c: (["sudo", "-n", *c] if c[0] == "tee" else c, "")
        )
        for rc, note, calls in (
            (0, None, 32),
            (124, "(32 port(s) skipped, sudo -n tee: timed out)", 1),
            (1, "(32 port(s) skipped, sudo -n tee: sudo: a password is required)", 1),
        ):
            said = (rc, "", "sudo: a password is required\n" if rc == 1 else "", rc == 124)
            with denied, sudo, mock.patch.object(resets, "run_with_timeout", return_value=said) as tee:
                (check,) = self._loop(("-glx_reset",)).checks
            self.assertEqual(tee.call_count, calls)
            self.assertEqual(tee.call_args.args[0][:3], ["sudo", "-n", "tee"])
            self.assertEqual(tee.call_args.kwargs, {"input": "1"})
            if note:
                self.assertIn(note, check.details)
            else:
                self.assertNotIn("rescan", check.details)

    def test_a_known_dropped_tray_is_not_counted_missing(self):
        drop_tray(self.root, "c")
        self.assertEqual(len(resets.recount_chips(self.root)[1]), 8)
        with mock.patch.object(resets, "KNOWN_DROPPED", {3}):
            self.assertEqual(resets.recount_chips(self.root), (24, []))
            drop_tray(self.root, "4")
            self.assertEqual(len(resets.recount_chips(self.root)[1]), 8)  # another tray still counts

    def test_a_refusing_gate_skips_the_reset_and_a_passing_gate_lets_it_run(self):
        phase = self._loop(("-glx_reset", "-glx_reset"), gate="sh -c 'echo busy: someone holds the chips; exit 3'")
        (check,) = phase.checks
        self.assertEqual(
            (check.status, check.details), (SKIP, "reset cannot run: reset gate: busy: someone holds the chips")
        )
        self.assertEqual(self.calls, [])
        self.assertEqual([c.status for c in self._loop(("-glx_reset",), gate="true").checks], [PASS])

    def test_with_no_gate_a_reset_needs_root_or_a_sudo_rule_for_tt_smi_or_its_ipmi_step(self):
        no = "reset cannot run: not root, and sudo -n -l lists no ALL, tt-smi or ipmitool raw 0x30 0x8B"
        for name, rules, ok in (
            ("no rules", (), False),
            ("another ipmitool read", ((True, "*ipmitool", ("sel", "elist")),), False),
            ("ALL", ((True, "", ()),), True),
            ("tt-smi", ((True, "*tt-smi", ()),), True),
            ("the IPMI step", ((True, "*ipmitool", ("raw", "0x30", "0x8B")),), True),
            (
                "the IPMI step, any arguments, any case",
                ((True, "/usr/bin/ipmitool", ("raw", "0x30", "0x8b", "*")),),
                True,
            ),
        ):
            with self.subTest(name), mock.patch.object(os, "geteuid", return_value=1000), mock.patch.object(
                sudo, "sudo_rules", return_value=rules
            ):
                self.calls.clear()
                (check,) = self._loop(("-glx_reset",)).checks
            smi = {"ALL": ["sudo", "-n", "env", "PYTHONUNBUFFERED=1"], "tt-smi": ["sudo", "-n"]}.get(name, [])
            smi += ["tt-smi", "-glx_reset"]
            self.assertEqual((check.status, self.calls), (PASS, [smi]) if ok else (SKIP, []))
            self.assertEqual(check.details == no, not ok)

    def test_cpld_banner_is_not_a_warning(self):
        def fake_run(cmd, dry_run=False, **kw):
            banner = "CPLD FW v1.16 or higher is required to use tt-smi -r on Galaxy systems."
            return subprocess.CompletedProcess(cmd, 0, stdout=banner, stderr="")

        with mock.patch.object(resets, "run", fake_run), contextlib.redirect_stdout(io.StringIO()):
            phase = Phase(name="reset_loop")
            resets.reset_loop("tt-smi", ("-glx_reset",), phase, dry_run=False, sys_root=self.root)
        phase.rollup()
        self.assertEqual([c.status for c in phase.checks], [PASS])
        self.assertEqual(phase.status, PASS)

    def _real_reset(self, body: str, timeout_s: float = 30) -> tuple[Phase, str]:
        phase, smi = Phase(name="reset_loop"), script(self.aux / "tt-smi", body)
        try:
            with mock.patch.object(resets, "RESET_TIMEOUT_S", timeout_s), contextlib.redirect_stdout(io.StringIO()):
                resets.reset_loop(
                    smi, ("-glx_reset",), phase, dry_run=False, sys_root=self.root, logs_dir=self.aux / "logs"
                )
        except subprocess.TimeoutExpired:
            pass
        return phase, (self.aux / "logs" / "reset_1_glx_reset.log").read_text()

    def test_the_log_holds_both_streams_and_the_exit_code(self):
        phase, text = self._real_reset("echo out; echo err >&2; exit 3\n")
        self.assertEqual((phase.checks[0].status, phase.checks[0].data["stdout_tail"]), (FAIL, "out\nerr\n"))
        self.assertTrue(text.startswith(f"$ {self.aux}/tt-smi -glx_reset\nout\nerr\n\nrc=3  duration="), text)

    def test_a_hung_reset_leaves_what_it_printed(self):
        _, text = self._real_reset("echo resetting; exec sleep 20\n", timeout_s=1)
        self.assertIn("resetting\n\nrc=none", text)

    def test_the_log_is_written_while_the_reset_runs(self):
        self._real_reset(f"echo resetting; cp {self.aux}/logs/*.log {self.aux}/seen\n")
        self.assertIn("resetting", (self.aux / "seen").read_text())

    def test_a_log_that_fills_up_does_not_stop_the_reset(self):
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))
        try:
            phase, text = self._real_reset("for i in $(seq 200); do printf '%0100d\\n' $i; done\necho x > $0.end\n")
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        self.assertEqual((phase.checks[0].status, len(text)), (PASS, 4096))
        self.assertTrue((self.aux / "tt-smi.end").exists())

    def test_a_log_that_cannot_be_written_does_not_stop_the_reset(self):
        (self.aux / "file").write_text("a file, not a dir")
        (self.aux / "full").mkdir()
        (self.aux / "full" / "reset_1_glx_reset.log").symlink_to("/dev/full")
        for logs in ("file", "full"):
            with self.subTest(logs):
                self.calls.clear()
                phase = self._loop(("-glx_reset",), logs_dir=self.aux / logs)
                self.assertEqual(([c.status for c in phase.checks], len(self.calls)), ([PASS], 1))

    def _lose_then_return(self):
        """A reset hook for fake_run: the first reset drops tray 3, the next brings it back."""
        lost = []
        stash = self._stash()

        def on_reset():
            if lost:
                shutil.rmtree(self.root)
                shutil.copytree(stash, self.root, symlinks=True)
            else:
                lost.append(1)
                drop_tray(self.root, "c")

        return on_reset

    def test_a_post_test_reset_that_loses_chips_fails_even_when_a_retry_brings_them_back(self):
        phase = Phase(name="post_test_reset")
        loop = functools.partial(resets.reset_loop, sys_root=self.root)
        with mock.patch.object(resets, "run", self._fake_run(self._lose_then_return())), mock.patch.object(
            resets, "reset_loop", loop
        ), mock.patch.object(resets, "resolve_tt_smi", lambda p: "tt-smi"), contextlib.redirect_stdout(io.StringIO()):
            resets.run_post_test_reset(None, ("-glx_reset", "-glx_reset"), phase, dry_run=False)
        self.assertEqual((phase.checks[-1].name, phase.checks[-1].status), ("post_test_reset_ok", FAIL))
        self.assertEqual(len(self.calls), 2)  # the loop stopped: no second reset of the plan

    def test_chips_back_on_the_second_round(self):
        phase = self._loop(("-glx_reset", "-glx_reset"), on_reset=self._lose_then_return())
        # The reset that lost the tray stays a FAIL, the retry's recovery is its own check, and the loop stops.
        self.assertEqual(
            [(c.name, c.status) for c in phase.checks],
            [("reset_1_glx_reset", FAIL), ("reset_1_glx_reset_round2", PASS)],
        )
        self.assertEqual(len(self.calls), 2)

    def test_the_hook_runs_after_a_tray_stays_down_then_a_recount(self):
        hook, logs = script(self.aux / "hook.sh", 'echo "$@" > "$4.args"\n'), self.aux / "logs"
        phase = self._loop(
            ("-glx_reset", "-glx_reset"), on_reset=lambda: drop_tray(self.root, "c"), hook=hook, logs_dir=logs
        )
        self.assertEqual([c.status for c in phase.checks], [FAIL, FAIL, FAIL])
        self.assertEqual(phase.checks[-1].name, "recount_reset_1_glx_reset")
        self.assertIn("after the hook (rc 0): still missing 0000:c1:00.0", phase.checks[-1].details)
        args = (logs / "reset_1_glx_reset.args").read_text().split()
        self.assertEqual(args, ["after", "reset_1_glx_reset", FAIL, str(logs / "reset_1_glx_reset")])
        self.assertEqual(len(self.calls), 2)  # the loop stops: no second reset of the plan

    def test_a_hung_hook_times_out_and_a_missing_hook_does_not_crash(self):
        hook = script(self.root / "slow-hook.sh", "exec sleep 5\n")
        out = self.root / "o"
        with mock.patch.object(hooks, "HOOK_TIMEOUT_S", 0.2), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hooks.call_hook(hook, "after", "x", FAIL, out, False), 124)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(hooks.call_hook(str(self.root / "no-such-hook"), "after", "x", FAIL, out, False), 127)

    def test_a_command_that_cannot_start_is_a_fail_with_the_error_in_its_log(self):
        log = self.root / "run.log"
        got = common.run_group([str(self.root / "no-such-bin")], {}, 5, log, threading.Event(), self.root, 1)
        self.assertEqual(got, ("fail", None))
        self.assertIn("no-such-bin", log.read_text())

    def test_a_gate_refusing_the_second_round_stops_the_loop(self):
        once, twice = self.root / "gate.once", self.root / "gate.twice"  # only the round-2 call is refused
        gate = script(
            self.aux / "gate.sh",
            f'[ -e "{once}" ] || {{ touch "{once}"; exit 0; }}\n[ -e "{twice}" ] && exit 0\ntouch "{twice}"; echo busy; exit 1\n',
        )
        taken, phases = [], []
        with mock.patch.object(resets, "take_snapshot", lambda *a: taken.append(a)), mock.patch.object(
            resets, "validate_snapshot", lambda *a: None
        ), mock.patch.object(resets, "print_phase_summary"):
            phase = self._loop(
                ("-glx_reset", "-glx_reset"),
                on_reset=lambda: drop_tray(self.root, "c"),
                gate=gate,
                snapshot_out=self.root / "snap",
                post_reset_phases=phases,
            )
        self.assertEqual([c.status for c in phase.checks], [FAIL, SKIP])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((taken, phases), ([], []))  # the refused round ends the loop before the snapshot

    def test_each_chip_maps_to_its_root_port_and_the_only_reset_is_glx_reset(self):
        ports = resets.chip_root_ports(self.root)
        self.assertEqual(len(ports), 32)
        self.assertEqual(ports["0000:44:00.0"], "0000:40:04.1")
        # tiers.py checks every tier's resets against these flags when it loads.
        self.assertEqual(resets.RESET_FLAGS, ("-glx_reset",))

    def test_the_first_reset_takes_the_name_it_is_given(self):
        phase = self._loop(("-glx_reset",), name="reset_end")
        self.assertEqual([c.name for c in phase.checks], ["reset_end"])


class TestPostTestResetOk(unittest.TestCase):
    def _ok(self, checks):
        phase = Phase(name="post_test_reset")

        def fake_loop(tt_smi, plan, ph, dry_run, **kw):
            for c in checks:
                ph.add(c)

        with mock.patch.object(resets, "reset_loop", fake_loop), mock.patch.object(
            resets, "resolve_tt_smi", lambda p: "tt-smi"
        ):
            resets.run_post_test_reset(None, ("-glx_reset",), phase, dry_run=False)
        return phase.checks[-1]

    def test_states(self):
        fail, ok = Check(name="reset_1_glx_reset", status=FAIL), Check(name="reset_1_glx_reset_round2", status=PASS)
        skip = Check(name="reset_1_glx_reset", status=SKIP, details="reset cannot run: reset gate: busy")
        for checks, status in (
            ([ok], PASS),
            ([skip], SKIP),
            ([fail], FAIL),
            ([fail, ok], FAIL),
            ([fail, skip], FAIL),
            ([ok, skip], SKIP),
        ):
            self.assertEqual(self._ok(checks).status, status)
        self.assertEqual(self._ok([skip]).details, "did not run: reset cannot run: reset gate: busy")

    def test_gate_and_hook_reach_the_reset_loop(self):
        loop = mock.Mock()
        with mock.patch.object(resets, "reset_loop", loop), mock.patch.object(resets, "resolve_tt_smi", lambda p: "s"):
            resets.run_post_test_reset(None, ("-glx_reset",), Phase(name="p"), False, gate="g", hook="h")
        self.assertEqual((loop.call_args.kwargs.get("gate"), loop.call_args.kwargs.get("hook")), ("g", "h"))


class TestFoldPostResetSnapshots(unittest.TestCase):
    def fold(self, initial: list[Check], post: list[Check]) -> dict:
        report = {"phases": {"snapshot": {"status": PASS, "checks": [asdict(c) for c in initial]}}}
        resets.fold_post_reset_snapshots(report, [(f"snapshot_after_{i}", Phase("s", checks=post)) for i in range(3)])
        return report

    def test_a_check_only_the_initial_snapshot_ran_is_not_a_change(self):
        count = Check(name="pcie_enum_count", status=PASS)
        report = self.fold([count, Check(name="host_fru_info", status=SKIP)], [count])
        stable = report["phases"]["snapshot"]["checks"][-1]
        self.assertEqual((stable["status"], stable["details"]), (PASS, "3/3 post-reset snapshots matched initial"))
        self.assertNotIn("Fault", "".join(verdict_lines(report)))

    def test_a_link_down_before_and_after_the_resets_is_no_change(self):
        before = Check(name="eth_links_up", status=WARN, data={"after_reset": FAIL})
        report = self.fold([before], [Check(name="eth_links_up", status=FAIL)])
        self.assertEqual(report["phases"]["snapshot"]["checks"][-1]["status"], PASS)

    def test_a_chip_lost_on_reset_still_gives_f06(self):
        report = self.fold([Check(name="pcie_enum_count", status=PASS)], [Check(name="pcie_enum_count", status=FAIL)])
        self.assertEqual(report["phases"]["snapshot"]["checks"][-1]["status"], WARN)
        self.assertIn("F06", verdict_lines(report)[0])

    def test_a_failed_post_reset_capture_is_a_change(self):
        report = self.fold([Check(name="pcie_enum_count", status=PASS)], [Check(name="snapshot_capture", status=FAIL)])
        self.assertEqual(report["phases"]["snapshot"]["checks"][-1]["status"], WARN)

    def unread_then_recovered(self, parts: list[str]) -> dict:
        """A chip that read all ones at the first snapshot (the capture failed), and every post-reset snapshot read 32."""
        error = "RuntimeError('tt-smi -f failed (rc=1): Read 0xffffffff over PCIe ID 29')"
        before = Check(name="snapshot_capture", status=FAIL, details=error, parts=parts)
        return self.fold([before], [Check(name="pcie_enum_count", status=PASS)])

    def test_a_chip_unreadable_before_the_reset_and_recovered_is_not_f06(self):
        report = self.unread_then_recovered(["0000:86:00.0 (UBB4/U6)"])
        stable = report["phases"]["snapshot"]["checks"][-1]
        self.assertEqual((stable["status"], stable["cause"]), (WARN, "PCIE/LINK"))
        text = "\n".join(verdict_lines(report))
        self.assertIn("F35", text)
        self.assertNotIn("F06", text)
        self.assertIn("0000:86:00.0 (UBB4/U6)", text)
        self.assertIn("did not answer before the reset", stable["details"])

    def test_an_unreadable_chip_the_error_does_not_name_is_unknown(self):
        report = self.unread_then_recovered([])
        stable = report["phases"]["snapshot"]["checks"][-1]
        self.assertEqual(stable["cause"], "UNKNOWN")
        text = "\n".join(verdict_lines(report))
        self.assertIn("F35", text)
        self.assertNotIn("all ones", text)

    def test_an_unreadable_chip_still_unreadable_after_the_reset_is_not_recovered(self):
        before = Check(name="snapshot_capture", status=FAIL, details="x", parts=["0000:86:00.0 (UBB4/U6)"])
        report = self.fold([before], [Check(name="snapshot_capture", status=FAIL, details="x")])
        self.assertNotIn("F35", "\n".join(verdict_lines(report)))

    def test_unread_chips_names_the_chip_by_bdf_tray_and_asic(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "devices" / "0000:86:00.0").mkdir(parents=True)
            node = root / "class" / "tenstorrent" / "tenstorrent!29"
            node.mkdir(parents=True)
            (node / "device").symlink_to(root / "devices" / "0000:86:00.0")
            error = "tt-smi -f failed (rc=1): Read 0xffffffff over PCIe ID 29; Read 0xffffffff over PCIe ID 7"
            self.assertEqual(snapshot.unread_chips(error, root), ["PCIe ID 7", "0000:86:00.0 (UBB4/U6)"])
            self.assertEqual(snapshot.unread_chips("tt-smi -f timed out after 120 s", root), [])


if __name__ == "__main__":
    unittest.main()
