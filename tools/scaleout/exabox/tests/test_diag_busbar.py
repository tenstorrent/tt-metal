#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""diag/busbar.py against stand-in loads, a fake sysfs and the fake in-band BMC."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
REPO_ROOT = TESTS_DIR.parents[3]
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))

from diag import busbar, captures, hooks, sensors, xchip  # noqa: E402
from diag.galaxy import expected_bdf, format_bdf  # noqa: E402
from diag.model import FAIL, PASS, SKIP, WARN, Phase  # noqa: E402
from diag.verdict import ROWS, verdict_lines  # noqa: E402
from test_diag_resets import fake_sysfs  # noqa: E402
from test_diag_sensors import SensorCase  # noqa: E402
from diag.busbar_plan import BUSBAR_STEPS, Step  # noqa: E402
from tiers import TIERS, select_stages  # noqa: E402

qc = busbar._quiet_clock()  # the parts' own quiet check, whose arc_send the quiets send through

REAL_RUN = subprocess.run
STORED_VDD_MIN = busbar.stored_vdd_min  # the stage tests stub it
BDFS = [expected_bdf(t, a) for t in range(1, 5) for a in range(1, 9)]
# UMD's chip-open line pairs metal device ids with /dev/tenstorrent numbers in order. Metal 7 opens /dev 6, not /dev 7,
# so a reader that took the metal id as the /dev number would name the wrong chip.
OPENING = "Opening local chip ids/PCIe ids: {5, 7}/[5, 6] and remote chip ids {}\n"


class BusbarCase(SensorCase):
    """SensorCase's fake BMC, plus a fake sysfs of 32 chips and stand-in loads (``self.loads[kind]`` is a python snippet)."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.sys = self.dir / "sys"
        fake_sysfs(self.sys)
        for i, bdf in enumerate(BDFS):
            node = self.sys / "class" / "tenstorrent" / f"tenstorrent!{i}"  # fake_sysfs built the entry
            dev = self.sys / "bus" / "pci" / "devices" / bdf
            (node / "tt_aiclk").write_text("800\n")
            (dev.resolve() / "current_link_speed").write_text("32.0 GT/s PCIe\n")
            (dev.resolve() / "current_link_width").write_text("16\n")
            (dev.resolve() / "hwmon" / "hwmon0").mkdir(parents=True)
            (dev.resolve() / "hwmon" / "hwmon0" / "temp1_input").write_text("45000\n")
        self.loads, self.sel, self.vdd_min, self.sent = {}, [], {}, []
        for p in (
            # The fake BMC answers ipmitool raw and the sudo list; anything else (the --hook script) really runs.
            mock.patch.object(
                sensors.subprocess,
                "run",
                lambda cmd, **kw: (self.fake.run if "raw" in cmd or cmd == ["sudo", "-n", "-l"] else REAL_RUN)(
                    cmd, **kw
                ),
            ),
            mock.patch.object(busbar, "LEG_FILE", self.dir / "leg.json"),
            mock.patch.object(busbar, "LOADS", {**busbar.LOADS, **{k: self._load(k) for k in ("didt", "max_util")}}),
            mock.patch.object(captures, "_read", lambda cmd, _dry: ("\n".join(self.sel), "")),
            mock.patch.object(busbar, "capture_events", lambda *a: None),
            mock.patch.object(busbar, "boot_id", lambda: "boot-a"),
            mock.patch.object(busbar, "QUIET_CAP_S", 0.2),
            mock.patch.object(busbar, "stored_vdd_min", lambda: self.vdd_min),
            mock.patch.object(qc, "arc_send", lambda cids, code, **_kw: self.sent.append((code, cids)) or {}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _load(self, kind):
        return lambda _tt_metal, _s: ([sys.executable, "-c", self.loads.get(kind, "print('ok')")], {})

    def run_stage(self, steps, hook=None, **kw):
        phase = Phase(name="busbar")
        busbar.run_busbar(self.dir, steps, phase, sensors.Bmc(), hook, False, self.dir / "logs", self.sys, 0.02, **kw)
        return phase, {c.name: c for c in phase.checks}


STEPS = (Step("burst1", 0, "didt", 1), Step("chunk1m", 0, "max_util", 1))


class TestSteps(unittest.TestCase):
    def test_modes_share_load_kinds_and_get_longer(self):
        names = {m: [s.name for s in sts] for m, sts in BUSBAR_STEPS.items()}
        self.assertEqual({s.load for s in BUSBAR_STEPS["smoke"]}, {s.load for s in BUSBAR_STEPS["weekly"]})
        self.assertEqual(names["smoke"], [n for n in names["weekly"] if n not in ("chunk2m", "chunk3m", "chunk4m")])
        full = [n for n in names["weekly"] if n != "chunk4m"]
        full[full.index("chunk3m") + 1 : full.index("chunk3m") + 1] = ["chunk25m", "chunk1m_after"]
        self.assertEqual(names["full"], full)
        self.assertTrue(set(names["daily"]) <= set(names["weekly"]))
        total = {m: sum(s.quiet_s + s.load_s for s in sts) for m, sts in BUSBAR_STEPS.items()}
        self.assertLess(total["smoke"], 120)
        self.assertLess(total["smoke"], total["daily"])
        self.assertLessEqual(total["daily"], 19.5 * 60)  # a fleet run's bus-bar stage
        self.assertLess(total["daily"], total["weekly"])
        self.assertLess(total["weekly"], total["full"])
        self.assertTrue(all(s.load in busbar.LOADS for sts in BUSBAR_STEPS.values() for s in sts))

    def test_default_parts_run_from_metal_whatever_the_galaxy_dir(self):
        parts = [s for sts in BUSBAR_STEPS.values() for s in sts if s.load == "part"]
        self.assertTrue(parts)
        for st in parts:
            self.assertEqual(Path(st.argv[0]).parent, busbar.GALAXY_DIR)
            self.assertTrue((busbar.GALAXY_DIR / st.argv[4]).is_file(), st.argv[4])
            with tempfile.TemporaryDirectory() as tmp:
                cmd, _env = busbar.part_cmd(Path(tmp), st.argv, Path(tmp) / "o", Path("/elsewhere"))
            self.assertEqual(cmd[1], st.argv[0])

    def test_tiers_and_stage_order(self):
        self.assertEqual(
            (TIERS["daily"].load_mode, TIERS["weekly"].load_mode, TIERS["full"].load_mode), ("daily", "weekly", "full")
        )
        self.assertEqual(select_stages(TIERS["weekly"], "reset,busbar,end").load_mode, "weekly")
        self.assertEqual(select_stages(TIERS["weekly"], "reset,end").load_mode, "")
        with self.assertRaises(ValueError):
            select_stages(TIERS["weekly"], "end,busbar")

    def test_the_quiet_jump_the_2s_poll_and_the_recount_stay(self):
        # The idle-to-burst jump needs every chip at or under 800 MHz before a load; the tray power reads run every 2 s.
        self.assertEqual((busbar.QUIET_MHZ, sensors.POLL_S), (800, 2.0))
        with tempfile.TemporaryDirectory() as tmp:
            sys_root = Path(tmp)
            fake_sysfs(sys_root)
            nodes = sorted((sys_root / "class" / "tenstorrent").iterdir())
            for i, node in enumerate(nodes):
                (node / "tt_aiclk").write_text("1350\n" if i == 3 else "800\n")
            with mock.patch.object(qc, "arc_send", lambda *a, **kw: {}):
                rec = busbar.settle_quiet("q", threading.Event(), sys_root, sys.executable, 0)
                self.assertEqual(len(rec["never"]), 1)
                (nodes[3] / "tt_aiclk").write_text("700\n")
                rec = busbar.settle_quiet("q", threading.Event(), sys_root, sys.executable, 0)
            self.assertEqual(rec["never"], [])


class TestStateDir(unittest.TestCase):
    """The leg file follows HC_BUSBAR_LEG_FILE, then TMPDIR; diag_runner's snapshot default follows TMPDIR (a full root disk)."""

    def where(self, code, **env):
        base = {k: v for k, v in os.environ.items() if k not in ("HC_BUSBAR_LEG_FILE", "TMPDIR")}
        out = subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(SUITE_DIR)!r}); {code}"],
            env={**base, **env},
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()

    def test_leg_file_dir(self):
        leg = "import diag.busbar as b; print(b.LEG_FILE)"
        tail = f"health-check-{os.getuid()}/busbar_leg.json"
        self.assertEqual(self.where(leg), f"/var/tmp/{tail}")
        self.assertEqual(self.where(leg, TMPDIR="/data/t"), f"/data/t/{tail}")
        self.assertEqual(self.where(leg, TMPDIR="/data/t", HC_BUSBAR_LEG_FILE="/data/s/leg.json"), "/data/s/leg.json")

    def test_snapshot_default(self):
        snap = "import diag_runner as d; print(d.build_diag_arg_parser().parse_args(['--tier', 'daily']).snapshot_out)"
        self.assertEqual(self.where(snap), "/tmp/diag_snapshot.json")
        self.assertEqual(self.where(snap, TMPDIR="/data/t"), "/data/t/diag_snapshot.json")


class TestGlueCopies(unittest.TestCase):
    def test_busbar_and_galaxy_glue_read_part_logs_alike(self):
        """galaxy/glue.py keeps its own copy so a caller's galaxy_dir runs alone; the two must not drift apart."""
        spec = importlib.util.spec_from_file_location("glue", SUITE_DIR / "galaxy" / "glue.py")
        glue = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(glue)
        for name in ("TAIL_LINES", "ETH_TIMEOUT", "CCL_ERR", "HANG_ERR", "LOG_LEVEL"):
            mine, theirs = getattr(busbar, name), getattr(glue, name)
            with self.subTest(name):
                self.assertEqual(getattr(mine, "pattern", mine), getattr(theirs, "pattern", theirs))


class TestHashVote(unittest.TestCase):
    @staticmethod
    def _log(hashes):
        return "\n".join(f"Device {d}: output hash core {x},{y} 0x{h:08x}" for d, x, y, h in hashes)

    def test_the_outvoted_chip_and_core_are_named(self):
        text = self._log([(d, 1, 2, 0xAB) for d in range(4)] + [(d, 1, 3, 0xCD if d != 2 else 0xCE) for d in range(4)])
        self.assertEqual(busbar.hash_vote(text), {2: [(1, 3)]})
        faults = busbar.numeric_faults(text, {2: "0000:c1:00.0"})
        self.assertEqual(list(faults), [format_bdf("0000:c1:00.0")])
        self.assertIn("outvoted on core 1,3", faults[format_bdf("0000:c1:00.0")])

    def test_no_majority_or_too_few_chips_names_no_chip(self):
        tie = self._log([(0, 1, 1, 1), (1, 1, 1, 1), (2, 1, 1, 2), (3, 1, 1, 2)])
        two = self._log([(0, 1, 1, 1), (1, 1, 1, 2)])
        for text in (tie, two, "Device 0: output hash core 1,1 skipped"):
            with self.subTest(text):
                self.assertEqual(busbar.hash_vote(text), {})
                self.assertEqual(busbar.numeric_faults(text, {}), {})

    def test_many_cores_are_cut_to_four(self):
        text = self._log([(d, x, 0, 8 if d == 0 else 7) for d in range(3) for x in range(6)])
        self.assertTrue(busbar.numeric_faults(text, {})["device 0"].endswith("on core 0,0, 1,0, 2,0, 3,0 and 2 more"))

    def test_max_util_runs_under_slow_dispatch_and_ends_before_its_hang_timeout(self):
        # Fast dispatch refuses the active-ETH kernels the test streams DRAM from, so it runs as the DIDT runner's
        # maxutil step does (tests/didt/runner_configs/weekly.json).
        weekly = json.loads((REPO_ROOT / "tests" / "didt" / "runner_configs" / "weekly.json").read_text())
        (runner_env,) = [st["env"] for st in weekly["steps"] if st["key"] == "maxutil:all-devices"]
        self.assertEqual(runner_env["TT_METAL_SLOW_DISPATCH_MODE"], "1")
        # Slowest launch: the runner's whole 4 min over its 2000 iterations, plus 70 ms of compute for 50000 loops
        # (5000 took about 7 ms under fast dispatch). Fastest: the compute alone.
        slowest = 240 / int(runner_env["MAX_UTIL_NUM_ITERATIONS"]) + 0.070
        for s in sorted({st.load_s for sts in BUSBAR_STEPS.values() for st in sts if st.load == "max_util"}):
            with self.subTest(load_s=s):
                cmd, env = busbar.LOADS["max_util"](Path("/x"), s)
                self.assertEqual(env["TT_METAL_SLOW_DISPATCH_MODE"], "1")
                self.assertEqual(env["MAX_UTIL_NUM_WL_LOOPS"], "50000")
                n = int(env["MAX_UTIL_NUM_ITERATIONS"])
                # Ends inside its timeout with half the bring-up allowance to spare, and still loads most of the step.
                self.assertLessEqual(n * slowest, s + busbar.BRINGUP_S / 2 + busbar.HANG_GRACE_S)
                self.assertGreaterEqual(n * 0.070, 0.4 * s)
                self.assertEqual(cmd[0], "/x/build_Release/test/didt/unit_tests_didt_max_util")

    def test_only_the_under_voltage_flags_are_not_trips(self):
        # Row F02's repair covers every flag that is not a trip; a new flag needs its own row.
        flags = set(sensors.WORD_BITS.values()) | set(sensors.INPUT_BITS.values())
        self.assertEqual(flags - sensors.TRIPS, {"VIN_UV_WARN", "VIN_UV_FAULT"})


class PartCase(BusbarCase):
    def setUp(self):
        super().setUp()
        self.galaxy = self.dir / "galaxy"
        self.galaxy.mkdir()
        p = mock.patch.object(busbar, "GALAXY_DIR", self.galaxy)
        p.start()
        self.addCleanup(p.stop)

    def prog(self, name: str, body: str) -> Step:
        (self.galaxy / name).write_text(body)
        return Step("p1", 0, "part", 1, argv=(name, "--out", "{out}/x.txt"))


class TestPartRunner(PartCase):
    def test_the_program_runs_with_its_out_directory_and_its_exit_judges_it(self):
        step = self.prog("prog.py", "import sys; open(sys.argv[2], 'w').write('hi'); print('done')")
        _, by = self.run_stage((step,))
        self.assertEqual(by["busbar_p1"].status, PASS)
        self.assertEqual((self.dir / "logs" / "p1" / "x.txt").read_text(), "hi")
        self.assertEqual((self.dir / "logs" / "busbar_p1.log").read_text().strip(), "done")
        _, by = self.run_stage((self.prog("prog.py", "raise SystemExit(3)"),))
        self.assertEqual(by["busbar_p1"].status, FAIL)

    def verdict(self) -> dict:
        return json.loads((self.dir / "logs" / "busbar_p1.json").read_text())

    def test_a_ccl_error_is_a_link_fault_in_the_verdict(self):
        self.run_stage((self.prog("prog.py", "print('TT_THROW: AllGather timed out'); raise SystemExit(1)"),))
        self.assertEqual(
            (self.verdict()["ok"], self.verdict()["link_fault"]),
            (False, busbar.ccl_error(["TT_THROW: AllGather timed out"])),
        )

    def test_a_hung_part_writes_its_verdict_before_the_stage_ends(self):
        step = self.prog("prog.py", "import time; print('Start sync device id: 6', flush=True); time.sleep(60)")
        with mock.patch.multiple(busbar, BRINGUP_S=0.5, HANG_GRACE_S=0, capture_events=lambda *a: None):
            _, by = self.run_stage((step,))
        self.assertIn("busbar_hang", by)
        v = self.verdict()
        self.assertEqual((v["ok"], v["hung"]), (False, True))

    def test_a_fail_line_fails_the_step_even_at_exit_0_and_names_the_line(self):
        step = self.prog("prog.py", "print('NUMERIC FAIL 81:00.0 (tray 2) chip 3: 2/9 mismatched')")
        _, by = self.run_stage((step,))
        self.assertEqual(by["busbar_p1"].status, FAIL)
        self.assertIn("NUMERIC FAIL 81:00.0", by["busbar_p1"].details)
        self.assertEqual(len(by["busbar_p1"].data["fails"]), 1)
        self.assertEqual(by["busbar_p1"].parts, [format_bdf("0000:81:00.0")])

    def test_a_numeric_or_chunk_warn_line_makes_a_clean_step_a_warn(self):
        for line in ("NUMERIC WARN tray 2 (8 chips: 81:00.0): 3 of 9 burst checked outputs not read back",
                     "CHUNK WARN part 2 off: timeout", "NUMERIC ERROR try1: no golden"):  # fmt: skip
            _, by = self.run_stage((self.prog("prog.py", f"print({line!r})"),))
            self.assertEqual(by["busbar_p1"].status, WARN, line)
            self.assertIn(line[:12], by["busbar_p1"].details)

    def test_a_quiet_warn_line_is_a_warn_check_and_does_not_fail_the_step(self):
        line = "QUIET WARN before chunk1m: chip(s) not at idle clock (<= 800 MHz) after 300 s: 0000:81:00.0 (tray 2) chip 3 at 1350 MHz"
        phase, by = self.run_stage((self.prog("prog.py", f"print({line!r})"),))
        warns = [c for c in phase.checks if c.name == "busbar_quiet_clock" and c.status == WARN]
        self.assertEqual(len(warns), 1)
        self.assertIn("81:00.0 (tray 2)", warns[0].details)
        self.assertEqual(warns[0].parts, [format_bdf("0000:81:00.0")])
        self.assertEqual(by["busbar_p1"].status, PASS)

    def test_a_fail_line_beside_a_setup_line_is_still_a_fail(self):
        noise = "ModuleNotFoundError: No module named 'extra'"
        step = self.prog(
            "prog.py",
            f"print({noise!r}); print('NUMERIC FAIL 81:00.0 (tray 2) chip 3: 2/9 mismatched'); raise SystemExit(1)",
        )
        _, by = self.run_stage((step,))
        self.assertEqual(by["busbar_p1"].status, FAIL)
        self.assertNotIn("setup_error", by["busbar_p1"].data)
        self.assertIn("NUMERIC FAIL 81:00.0", by["busbar_p1"].details)


class TestLinkFault(PartCase):
    """A failed part is a link fault when its own last lines carry a CCL error."""

    def run_part(self, say="", rc=1):
        _, by = self.run_stage((self.prog("prog.py", f"import sys\nprint({say!r}); sys.exit({rc})"),))
        return by

    def test_a_ccl_error_in_the_last_lines_is_a_link_fault(self):
        by = self.run_part(say="Timed out while waiting for active ethernet core")
        self.assertEqual(by["busbar_link_fault"].status, FAIL)
        self.assertEqual(by["busbar_link_fault"].ip, "eth")
        self.assertNotIn("busbar_p1", by)

    def test_the_parts_own_link_fail_wins_over_its_mismatch_lines(self):
        by = self.run_part(say="Device 3 PCC: 0.5\nLINK FAIL prog.py: CCL parts alone failed (chunk 1)")
        self.assertEqual(by["busbar_link_fault"].status, FAIL)
        self.assertNotIn("busbar_numeric", by)

    def test_a_parts_hang_exit_is_a_hang_and_ends_the_stage(self):
        step = self.prog("prog.py", "import os\nprint('HANG EXIT chip 3 stopped answering', flush=True); os._exit(3)")
        _, by = self.run_stage((step, step._replace(name="p2")))
        self.assertEqual(by["busbar_hang"].status, FAIL)
        self.assertNotIn("busbar_p2", by)

    def test_past_its_time_a_part_is_hung_only_when_its_beat_stands_still(self):
        beat = "import pathlib, sys, time\nb = pathlib.Path(sys.argv[2]).with_name('beat')\n"
        slow = beat + "for i in range(25): b.write_text(str(i)); time.sleep(0.1)"
        still = beat + "b.write_text('0'); time.sleep(60)"
        for body, name, status in ((slow, "busbar_p1", PASS), (still, "busbar_hang", FAIL)):
            with self.subTest(name), mock.patch.multiple(
                busbar, BRINGUP_S=0, HANG_GRACE_S=0, BEAT_S=1, capture_events=lambda *a: None
            ):
                _, by = self.run_stage((self.prog("prog.py", body),))
                self.assertEqual(by[name].status, status)
                self.assertEqual("busbar_hang" in by, status == FAIL)

    def test_a_logged_line_or_a_plain_error_is_not(self):
        for say in ("2026 | info | Timed out while waiting for active ethernet core", "ValueError: bad shape"):
            with self.subTest(say):
                by = self.run_part(say=say)
                self.assertEqual(by["busbar_p1"].status, FAIL)
                self.assertNotIn("busbar_link_fault", by)

    def test_an_old_ccl_error_before_the_last_40_lines_does_not_count(self):
        old = "Timed out while waiting for active ethernet core"
        by = self.run_part(say="\n".join([old] + [f"line {i}" for i in range(40)]))
        self.assertNotIn("busbar_link_fault", by)
        by = self.run_part(say="\n".join([old] + [f"line {i}" for i in range(39)]))
        self.assertIn("busbar_link_fault", by)


class TestParse(unittest.TestCase):
    bdfs = dict(enumerate(BDFS))

    def test_numeric_names_the_chip(self):
        text = "Device 0 PCC: 1.0\nDevice 9 output differs from the other chips\nDevice 4 PCC: 0.998\n"
        self.assertEqual(
            sorted(busbar.numeric_faults(text, self.bdfs)), sorted([format_bdf(BDFS[9]), format_bdf(BDFS[4])])
        )

    def test_xchip_plugin_fails_and_names_the_odd_chip(self):
        torch = types.SimpleNamespace(equal=lambda a, b: a == b)
        warned = []
        pool = xchip._pool(torch, types.SimpleNamespace(warning=warned.append))(2)
        xchip._device_ids[:] = [10, 11, 12, 13]
        self.assertEqual(list(pool.map(torch.equal, [1, 1, 1, 1], [1, 1, 2, 1])), [True, True, False, True])
        self.assertEqual(warned, ["Device 12 output differs from the other chips"])
        self.assertEqual(list(pool.map(str, [1])), ["1"])

    def test_cross_chip_outliers(self):
        for outputs, want in (([1, 1, 2, 1], [2]), ([1, 1, 1], []), ([1, 3, 1, 3, 3], [0, 2])):
            self.assertEqual(xchip.cross_chip_outliers(outputs, lambda a, b: a == b), want)

    def test_hung_chip_is_the_open_sync(self):
        text = "Start sync device id: 3\nEnd sync device id: 3\nStart sync device id: 7\n"
        self.assertEqual(busbar.hung_chip(text, self.bdfs), format_bdf(BDFS[7]))
        self.assertEqual(busbar.hung_chip("Start sync device id: 3\nEnd sync device id: 3\n", self.bdfs), "")


class TestStage(BusbarCase):
    def test_clean_steps_pass_with_their_load_line(self):
        _, by = self.run_stage(STEPS)
        self.assertEqual((by["busbar_burst1"].status, by["busbar_chunk1m"].status), (PASS, PASS))
        self.assertTrue(any(k.startswith("tray1/") for k in by["busbar_chunk1m"].data))
        self.assertNotIn("busbar_hsc_trip", by)
        self.assertFalse((self.dir / "leg.json").exists())

    def test_loads_run_from_the_tt_metal_checkout(self):
        self.loads["didt"] = "import os; print(os.getcwd())"
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.sys)
        self.run_stage(STEPS[:1])
        self.assertEqual((self.dir / "logs" / "busbar_burst1.log").read_text().strip(), str(self.dir))

    def test_numeric_fault_fails_naming_the_chip_and_its_stored_vdd_min(self):
        chip = format_bdf(BDFS[5])
        self.vdd_min = {chip: 760, format_bdf(BDFS[6]): 700}
        self.loads["didt"] = f"print({OPENING!r}); print('Device 5 output differs from the other chips')"
        _, by = self.run_stage(STEPS)
        self.assertEqual(by["busbar_numeric"].status, FAIL)
        self.assertEqual(by["busbar_numeric"].parts, [chip])
        self.assertEqual(by["busbar_numeric"].data["vdd_min_mv"], {chip: 760})
        self.assertIn("vdd_min 760 mV", by["busbar_numeric"].details)

    def test_stored_vdd_min_reads_each_chip(self):
        out = f"{BDFS[0]} 760\n{BDFS[1]} 700\nno pyluwen\n"
        done = subprocess.CompletedProcess([], 0, stdout=out, stderr="")
        with mock.patch.object(busbar.subprocess, "run", lambda *a, **kw: done):
            self.assertEqual(STORED_VDD_MIN(), {format_bdf(BDFS[0]): 760, format_bdf(BDFS[1]): 700})

    def test_hsc_trip_fails_on_its_tray(self):
        self.fake.set(2, sensors.HSC_ADDRS[0], 0x79, 0x0040)
        self.assertNotIn("busbar_hsc_trip", self.run_stage(STEPS)[1])  # latched before the stage: not a new trip
        self.fake.set(2, sensors.HSC_ADDRS[0], 0x79, 0)
        poll = captures.poll_hsc
        with mock.patch.object(busbar, "poll_hsc", lambda *a: (self.fake.set(2, 0x40, 0x79, 0x0040), poll(*a))):
            phase, by = self.run_stage(STEPS)
        self.assertEqual(by["busbar_hsc_trip"].status, FAIL)
        self.assertIn("tray 2", by["busbar_hsc_trip"].details)
        report = {"phases": {"busbar": asdict(phase)}}
        self.assertTrue(any(ROWS["F01"].do.replace("that tray", "UBB2") in line for line in verdict_lines(report)))

    def test_hang_is_captured_before_the_load_is_stopped(self):
        # metal id 7 opens /dev/tenstorrent 6, so the hung chip is BDFS[6]
        self.loads[
            "didt"
        ] = f"print({OPENING!r}, flush=True); import time; print('Start sync device id: 7', flush=True); time.sleep(60)"
        alive = []
        with mock.patch.multiple(
            busbar, BRINGUP_S=0.5, HANG_GRACE_S=0, capture_events=lambda *a: alive.append(True)
        ), mock.patch.object(busbar, "kill_process_group", wraps=busbar.kill_process_group) as stop:
            _, by = self.run_stage(STEPS)
        self.assertEqual(alive, [True])
        stop.assert_called_once()
        self.assertEqual(by["busbar_hang"].parts, [format_bdf(BDFS[6])])
        self.assertIn("access stopped", by["busbar_hang"].details)
        self.assertEqual(by["busbar_hang"].data["step"], STEPS[0].name)
        self.assertNotIn("busbar_chunk1m", by)  # the stage ends at the hang

    def test_after_says_fail_for_a_hung_step(self):
        self.loads["didt"] = "import time; print('Start sync device id: 6', flush=True); time.sleep(60)"
        hook = self.dir / "hook.sh"
        hook.write_text(f'#!/bin/sh\necho "$1 $2 $3" >> {self.dir}/hook.log\n')
        hook.chmod(0o755)
        with mock.patch.multiple(busbar, BRINGUP_S=0.5, HANG_GRACE_S=0, capture_events=lambda *a: None):
            _, by = self.run_stage(STEPS, hook=str(hook))
        self.assertEqual(by["busbar_hang"].status, FAIL)
        self.assertEqual((self.dir / "hook.log").read_text().splitlines(), ["before burst1 -", "after burst1 fail"])

    def test_lost_chip_ends_the_loads(self):
        lost = format_bdf(BDFS[3])
        counts = iter([(32, []), (31, [lost])])
        with mock.patch.object(busbar, "recount_chips", lambda _r: next(counts)):
            _, by = self.run_stage(STEPS)
        self.assertEqual((by["busbar_chip_lost"].status, by["busbar_chip_lost"].parts), (FAIL, [lost]))
        self.assertNotIn("busbar_chunk1m", by)

    def test_reboot_during_a_leg_is_a_power_fail(self):
        during = (FAIL, "host rebooted during chunk1m -> POWER: PSU/feed, see SEL")
        for until, want in (
            (None, during),  # a leg file with no end
            (time.time() + 3600, during),  # booted before the leg's end
            (1, (WARN, "host booted after chunk1m's window; see SEL")),  # booted after it
        ):
            with self.subTest(until=until):
                leg = {"leg": "chunk1m", "run": str(self.dir / "logs"), "boot_id": "boot-old"}
                (self.dir / "leg.json").write_text(json.dumps({**leg, **({} if until is None else {"until": until})}))
                c = self.run_stage(STEPS)[1]["busbar_reboot"]
                self.assertEqual((c.status, c.details), want)

    def test_a_part_that_ran_past_its_time_keeps_its_reboot_window_open_by_its_beat(self):
        leg = {"leg": "chunk1m", "run": str(self.dir / "logs"), "boot_id": "boot-old", "until": 1}
        beat = self.dir / "logs" / "chunk1m" / "beat"
        beat.parent.mkdir(parents=True)
        for last, want in ((time.time(), FAIL), (1, WARN)):  # booted soon after the last beat, booted long after it
            with self.subTest(last=last):
                (self.dir / "leg.json").write_text(json.dumps(leg))
                beat.write_text("launch 7")
                os.utime(beat, (last, last))
                self.assertEqual(self.run_stage(STEPS)[1]["busbar_reboot"].status, want)

    def test_a_leg_of_an_earlier_run_is_carried_over_not_this_runs_reboot(self):
        for run in (str(self.dir / "earlier-logs"), None):  # another run's leg, and a leg that names no run
            with self.subTest(run=run):
                leg = {"leg": "pv", "boot_id": "boot-old", "until": time.time() + 3600, **({"run": run} if run else {})}
                (self.dir / "leg.json").write_text(json.dumps(leg))
                c = self.run_stage(STEPS)[1]["busbar_reboot"]
                self.assertEqual(c.status, WARN)
                self.assertIn("rebooted during pv of an earlier run (carried over", c.details)
                self.assertNotIn("POWER", c.details + c.cause)

    def test_a_leg_of_an_earlier_run_that_ended_before_the_boot_is_not_a_reboot_during_it(self):
        leg = {"leg": "pv", "run": str(self.dir / "earlier-logs"), "boot_id": "boot-old", "until": 1}
        (self.dir / "leg.json").write_text(json.dumps(leg))
        c = self.run_stage(STEPS)[1]["busbar_reboot"]
        self.assertEqual((c.status, c.details), (WARN, "host booted after pv's window; see SEL"))

    def test_a_missing_tool_is_a_setup_error_not_a_hardware_fail(self):
        gone = str(self.dir / "build_Release" / "unit_tests_didt_max_util")
        for step, load, cmd in (
            (STEPS[1], "max_util", [gone, "--gtest_filter=x"]),  # a binary not built
            (Step("pcie1", 0, "pcie_bw", 1), "pcie_bw", [gone]),
        ):
            with self.subTest(load=load), mock.patch.dict(busbar.LOADS, {load: lambda *_, c=cmd: (c, {})}):
                phase, by = self.run_stage((step,))
                c = by["busbar_" + step.name]
                self.assertEqual((c.status, c.cause, c.repair), (SKIP, "", ""))
                self.assertIn("unit_tests_didt_max_util is not built", c.data["setup_error"])
                self.assertNotIn("busbar_numeric", by)

    def test_a_pytest_usage_error_or_a_kernel_build_error_is_a_setup_error(self):
        for out, named in (
            ("pytest: error: unrecognized arguments: --didt-workload-iterations 51", "--didt-workload-iterations"),
            ("ERROR: file or directory not found: tests/ttnn/test_all_gather_fabric2d.py", "test_all_gather_fabric2d"),
            ("fatal error: fabric/kernels/router_init.hpp: No such file or directory", "router_init.hpp"),
            ("ModuleNotFoundError: No module named 'ttnn'", "ttnn"),
        ):
            with self.subTest(out=out):
                self.loads["didt"] = f"print({out!r}); raise SystemExit(4)"
                _, by = self.run_stage(STEPS[:1])
                self.assertEqual((by["busbar_burst1"].status, by["busbar_burst1"].ip), (SKIP, "other"))
                self.assertIn(named, by["busbar_burst1"].data["setup_error"])

    def test_a_crash_traceback_is_a_setup_error_not_a_hardware_fail(self):
        for out, named in (
            (
                "Traceback (most recent call last):\n"
                '  File "/opt/ttnn/galaxy/fabric_repro.py", line 12, in <module>\n'
                "ModuleNotFoundError: No module named 'ttnn'",
                "ttnn",
            ),
            (
                "FAILED tests/ttnn/unit_tests/operations/ccl/test_all_gather_fabric2d.py::test_all_gather - "
                "RuntimeError: TT_THROW @ build.cpp\n"
                "fatal error: fabric/kernels/router_init.hpp: No such file or directory",
                "router_init.hpp",
            ),
        ):
            with self.subTest(out=out):
                self.loads["didt"] = f"print({out!r}); raise SystemExit(1)"
                _, by = self.run_stage(STEPS[:1])
                self.assertEqual((by["busbar_burst1"].status, by["busbar_burst1"].ip), (SKIP, "other"))
                self.assertIn(named, by["busbar_burst1"].data["setup_error"])
                self.assertNotIn("busbar_link_fault", by)

    def test_a_hardware_finding_wins_over_an_incidental_setup_line(self):
        noise = "ModuleNotFoundError: No module named 'extra'"
        self.loads[
            "didt"
        ] = f"print({noise!r}); print('Device 5 output differs from the other chips'); raise SystemExit(1)"
        _, by = self.run_stage(STEPS[:1])
        self.assertEqual(by["busbar_numeric"].status, FAIL)
        self.assertNotIn("setup_error", by["busbar_numeric"].data)

    def test_a_ccl_error_beside_a_setup_line_is_still_a_fail(self):
        noise = "ModuleNotFoundError: No module named 'extra'"
        self.loads[
            "didt"
        ] = f"print({noise!r}); print('Timed out while waiting for active ethernet core'); raise SystemExit(1)"
        _, by = self.run_stage(STEPS[:1])
        self.assertEqual(by["busbar_burst1"].status, FAIL)
        self.assertNotIn("setup_error", by["busbar_burst1"].data)

    def test_a_step_that_ended_ok_is_never_a_setup_error(self):
        self.loads["didt"] = "print('Failed to compile a spare kernel, retrying')"
        _, by = self.run_stage(STEPS[:1])
        self.assertEqual(by["busbar_burst1"].status, PASS)

    def test_new_sel_power_line_is_a_power_fail(self):
        orig = busbar._after_step

        def after(*a):
            if not self.sel:
                self.sel.append("1 | Power Supply #0x51 | Power Supply AC lost | Asserted")
            return orig(*a)

        with mock.patch.object(busbar, "_after_step", after):
            phase, by = self.run_stage(STEPS)
        self.assertIn("host power event during burst1 -> POWER", by["busbar_reboot"].details)
        self.assertEqual([c.name for c in phase.checks].count("busbar_reboot"), 1)

    def run_with_sel(self, start, after_load):
        """the SEL's power lines at the stage start, then as read after each step"""
        self.sel[:] = start
        orig = busbar._after_step

        def after(*a):
            self.sel[:] = after_load
            return orig(*a)

        with mock.patch.object(busbar, "_after_step", after):
            return self.run_stage(STEPS)

    # SEL power lines dated long before and long after any step's start
    OLD_A = "5 | 01/02/2000 | 02:10:18 | Power Supply PSU_Redundancy | Redundancy Lost | Asserted"
    OLD_B = "7b0 | 01/03/2000 | 19:49:37 | Power Unit PowerState | Power off/down | Deasserted"
    NEW_C = "7c1 | 01/04/2099 | 11:20:00 | Power Supply PSU1_Input | Power Supply AC lost | Asserted"

    def test_a_longer_sel_with_no_new_power_line_is_no_fail(self):
        a, c = self.OLD_A, self.NEW_C  # c is dated after the step start, but the start read had it
        _, by = self.run_with_sel([a, c], [a, a, c])  # the list grew, but only by a line the start read had
        self.assertNotIn("busbar_reboot", by)

    def test_an_old_record_the_start_read_missed_is_no_fail(self):
        _, by = self.run_with_sel([self.OLD_A], [self.OLD_A, self.OLD_B])
        self.assertNotIn("busbar_reboot", by)

    def test_a_sel_fail_quotes_the_new_line_not_the_last_one(self):
        a, b, c = self.OLD_A, self.OLD_B, self.NEW_C
        _, by = self.run_with_sel([a, b], [a, c, b])
        self.assertEqual(by["busbar_reboot"].status, FAIL)
        self.assertIn(f"see SEL: {c}", by["busbar_reboot"].details)
        self.assertNotIn(b, by["busbar_reboot"].details)

    def test_an_undated_line_is_new_only_if_the_start_read_lacks_it(self):
        u1 = "1 | Pre-Init | Power Unit PowerState | Power off/down | Asserted"
        u2 = "2 | Pre-Init | Power Supply PSU1_Input | Power Supply AC lost | Asserted"
        _, by = self.run_with_sel([u1], [u1])
        self.assertNotIn("busbar_reboot", by)
        _, by = self.run_with_sel([u1], [u1, u2])
        self.assertEqual(by["busbar_reboot"].status, FAIL)
        self.assertIn(f"see SEL: {u2}", by["busbar_reboot"].details)

    def test_sigterm_stops_the_load_cleanly(self):
        self.loads["didt"] = "import time; time.sleep(60)"
        got = []
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        outer = lambda *_: got.append(1)  # noqa: E731 - the runner's own handler
        signal.signal(signal.SIGTERM, outer)
        timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
        timer.daemon = True
        self.addCleanup(timer.cancel)
        timer.start()
        t0 = time.monotonic()
        _, by = self.run_stage(STEPS)
        self.assertLess(time.monotonic() - t0, 30)
        self.assertEqual(by["busbar_burst1"].details, "stopped by SIGTERM at burst1")
        self.assertIs(signal.getsignal(signal.SIGTERM), outer)
        self.assertEqual(got, [1])  # passed on once the load is stopped

    def test_after_says_stopped_for_a_sigterm_in_the_quiet_or_the_load(self):
        self.loads["didt"] = "import time; time.sleep(60)"
        hook = self.dir / "hook.sh"
        hook.write_text(f'#!/bin/sh\necho "$1 $2 $3" >> {self.dir}/hook.log\n')
        hook.chmod(0o755)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        signal.signal(signal.SIGTERM, lambda *_: None)
        for quiet_s in (60, 0):  # stopped in the step's quiet, then in its load
            with self.subTest(quiet_s=quiet_s):
                (self.dir / "hook.log").unlink(missing_ok=True)
                timer = threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGTERM))
                timer.daemon = True
                self.addCleanup(timer.cancel)
                timer.start()
                self.run_stage((Step("burst1", quiet_s, "didt", 1), STEPS[1]), hook=str(hook))
                events = (self.dir / "hook.log").read_text().splitlines()
                self.assertEqual(events, ["before burst1 -", "after burst1 stopped"])

    def test_quiet_clock_cap_names_the_chips(self):
        (self.sys / "class" / "tenstorrent" / "tenstorrent!2" / "tt_aiclk").write_text("1350\n")
        _, by = self.run_stage(STEPS[:1])
        self.assertEqual(by["busbar_quiet_clock"].parts, [format_bdf(BDFS[2])])

    def test_a_failed_idle_request_is_named_in_the_warn(self):
        (self.sys / "class" / "tenstorrent" / "tenstorrent!2" / "tt_aiclk").write_text("1350\n")
        with mock.patch.object(qc, "arc_send", lambda *a, **kw: {"sent": 0, "failed": [], "error": "no tt_umd"}):
            _, by = self.run_stage(STEPS[:1])
        self.assertIn("the idle request failed: no tt_umd", by["busbar_quiet_clock"].details)

    def test_every_quiet_sends_the_idle_request_and_is_recorded_a_pass(self):
        # each step's load is its own process; tt-umd's close leaves chips at full clock, so the quiet asks for idle
        phase, _ = self.run_stage(STEPS)
        quiets = [c for c in phase.checks if c.name == "busbar_quiet_clock"]
        self.assertEqual([c.status for c in quiets], [PASS, PASS])
        self.assertEqual([c.data["label"] for c in quiets], ["before burst1", "before chunk1m"])
        self.assertEqual([(code, len(cids)) for code, cids in self.sent], [(0x54, 32), (0x54, 32)])

    def test_a_smoke_quiet_cap_replaces_the_long_wait_and_is_logged_not_warned(self):
        (self.sys / "class" / "tenstorrent" / "tenstorrent!2" / "tt_aiclk").write_text("1350\n")
        with mock.patch.object(busbar, "QUIET_CAP_S", 600), mock.patch.object(busbar, "log") as log:
            t0 = time.monotonic()
            phase, by = self.run_stage(STEPS[:1], quiet_cap_s=0.05)
        self.assertLess(time.monotonic() - t0, 30)  # not the 600 s cap
        self.assertNotIn("busbar_quiet_clock", by)
        self.assertIn(format_bdf(BDFS[2]), " ".join(str(c.args[0]) for c in log.call_args_list))
        self.assertEqual(by["busbar_burst1"].status, PASS)

    def test_link_change_is_a_warn(self):
        dev = (self.sys / "bus" / "pci" / "devices" / BDFS[1]).resolve()
        self.loads["didt"] = f"open({str(dev / 'current_link_width')!r}, 'w').write('8\\n')"
        _, by = self.run_stage(STEPS[:1])
        self.assertEqual(by["busbar_pcie_link"].parts, [format_bdf(BDFS[1])])

    def test_a_hook_load_slot(self):
        pv = (Step("pv", 0, "hook:pv", 5),)
        _, by = self.run_stage(pv)
        self.assertEqual(by["busbar_pv"].status, SKIP)
        hook = self.dir / "hook.sh"
        hook.write_text(
            f'#!/bin/sh\n[ "$1" = load ] || exit 0\necho "$@" "$(pwd)" "$HC_HOOK_LOAD" > {self.dir}/hook.args\n'
            'exit "${RC:-0}"\n'
        )
        hook.chmod(0o755)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.dir.parent)  # a relative --hook still runs once the loads' cwd is the tt-metal root
        _, by = self.run_stage(pv, hook=f"{self.dir.name}/hook.sh")
        self.assertEqual(by["busbar_pv"].status, PASS)
        args = (self.dir / "hook.args").read_text().split()
        self.assertEqual(args, ["load", "pv", "5", str(self.dir / "logs"), str(self.dir), "pv"])
        _, by = self.run_stage((Step("pv", 0, "hook:pv", 5, env={"RC": "3"}),), hook=str(hook))
        self.assertEqual(by["busbar_pv"].status, FAIL)

    def test_a_hook_load_runs_by_name_with_the_step_env_and_its_rc_judges_it(self):
        _, by = self.run_stage((Step("heavy", 0, "hook:heavy", 7),))
        self.assertEqual(by["busbar_heavy"].status, SKIP)
        hook = self.dir / "hook.sh"
        hook.write_text(
            f'#!/bin/sh\n[ "$1" = load ] || exit 0\necho "$@" "$HC_HOOK_LOAD" "$TRAYS" "$HC_MARK" > {self.dir}/hook.args\n'
            'exit "${RC:-0}"\n'
        )
        hook.chmod(0o755)
        with mock.patch.dict(os.environ, {"HC_MARK": "inherited"}):  # the process env reaches the hook too
            _, by = self.run_stage((Step("heavy", 0, "hook:heavy", 7, env={"TRAYS": "2"}),), hook=str(hook))
        self.assertEqual(by["busbar_heavy"].status, PASS)
        args = (self.dir / "hook.args").read_text().split()
        self.assertEqual(args, ["load", "heavy", "7", str(self.dir / "logs"), "heavy", "2", "inherited"])
        _, by = self.run_stage((Step("heavy", 0, "hook:heavy", 7, env={"RC": "3"}),), hook=str(hook))
        self.assertEqual(by["busbar_heavy"].status, FAIL)

    def test_a_hook_load_may_run_its_step_length_past_the_hook_bound_and_a_hung_one_is_cut(self):
        hook = self.dir / "hook.sh"
        hook.write_text('#!/bin/sh\n[ "$1" = load ] || exit 0\nexec sleep "${NAP:-0}"\n')
        hook.chmod(0o755)
        step = lambda nap: (Step("heavy", 0, "hook:heavy", 1, env={"NAP": nap}),)  # noqa: E731
        with mock.patch.object(hooks, "HOOK_TIMEOUT_S", 0.2):  # bound 0.2 s, the step's 1 s on top
            _, by = self.run_stage(step("0.6"), hook=str(hook))
            self.assertEqual(by["busbar_heavy"].status, PASS)  # past the bound, within bound + step length
            _, by = self.run_stage(step("5"), hook=str(hook))
            self.assertEqual(by["busbar_heavy"].status, FAIL)  # hung: cut at bound + step length, rc 124

    def test_hook_runs_before_and_after_each_step_and_before_rc_1_skips_it(self):
        hook = self.dir / "hook.sh"
        hook.write_text(f'#!/bin/sh\necho "$1 $2 $3" >> {self.dir}/hook.log\n[ "$1 $2" != "before burst1" ]\n')
        hook.chmod(0o755)
        _, by = self.run_stage(STEPS, hook=str(hook))
        self.assertEqual((by["busbar_burst1"].status, by["busbar_chunk1m"].status), (SKIP, PASS))
        self.assertEqual(by["busbar_burst1"].details, "skipped by the hook (before: rc 1)")
        events = (self.dir / "hook.log").read_text().splitlines()
        self.assertEqual(events, ["before burst1 -", "after burst1 skip", "before chunk1m -", "after chunk1m pass"])

    def test_a_load_that_is_not_the_hooks_says_when_it_starts_to_the_captures(self):
        seen = []
        with mock.patch.object(hooks, "CAPTURE", lambda *a: seen.append(a)):
            self.run_stage(STEPS[:1])
        self.assertEqual([e for e in seen if e[0] == "load"], [("load", "burst1", "1")])

    def test_after_says_fail_for_a_failed_step(self):
        self.loads["didt"] = "raise SystemExit(3)"
        hook = self.dir / "hook.sh"
        hook.write_text(f'#!/bin/sh\n[ "$1" = after ] && echo "$2 $3" >> {self.dir}/hook.log\nexit 0\n')
        hook.chmod(0o755)
        _, by = self.run_stage(STEPS, hook=str(hook))
        self.assertEqual(by["busbar_burst1"].status, FAIL)
        self.assertEqual((self.dir / "hook.log").read_text().splitlines(), ["burst1 fail", "chunk1m pass"])

    def test_a_step_env_reaches_its_load(self):
        self.loads["didt"] = "import os; raise SystemExit(0 if os.environ.get('MAX_UTIL_X') == '70' else 3)"
        _, by = self.run_stage((Step("burst1", 0, "didt", 1, env={"MAX_UTIL_X": "70"}),))
        self.assertEqual(by["busbar_burst1"].status, PASS)
        _, by = self.run_stage((Step("burst1", 0, "didt", 1),))
        self.assertEqual(by["busbar_burst1"].status, FAIL)

    def test_call_hook_refuses_an_event_not_in_the_table(self):
        with self.assertRaises(ValueError):
            busbar.call_hook("true", "stage-done", "x", "-", self.dir, False)
        self.assertEqual(busbar.call_hook("true", "stage-end", "x", PASS, self.dir, False), 0)

    def test_a_boot_exactly_at_the_legs_end_is_still_during_it(self):
        leg = {"leg": "chunk1m", "run": str(self.dir / "logs"), "boot_id": "boot-old", "until": 1_000_000.0}
        (self.dir / "leg.json").write_text(json.dumps(leg))
        with mock.patch.object(busbar, "boot_time", lambda: 1_000_000.0):
            c = self.run_stage(STEPS)[1]["busbar_reboot"]
        self.assertEqual(c.status, FAIL)

    def test_numeric_fault_carries_the_load_clock(self):
        clk = self.sys / "class" / "tenstorrent" / "tenstorrent!5" / "tt_aiclk"
        self.loads["didt"] = (
            f"print({OPENING!r}); import time; open({str(clk)!r}, 'w').write('1350'); time.sleep(1.5); "
            f"open({str(clk)!r}, 'w').write('800'); print('Device 5 output differs from the other chips')"
        )
        _, by = self.run_stage(STEPS[:1])
        chip = format_bdf(BDFS[5])
        self.assertEqual(by["busbar_numeric"].data["aiclk_mhz"], {chip: 1350})
        self.assertIn("AICLK 1350 MHz", by["busbar_numeric"].details)


class Clock:
    """The poll's test clock: time moves only when the poll sleeps or waits, so a busy host cannot open a gap. Another
    holder takes the real I2C lock while ``busy(now)``, writing ``who`` into it, and the poll stops at ``until``."""

    def __init__(self, busy, who: str, until: float):
        self.now, self.busy, self.who, self.until = 0.0, busy, who, until
        self.f = open(os.environ["HSC_I2C_LOCK"], "a+")
        self.held = False
        self.sleep(0)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s
        if self.busy(self.now) != self.held:
            self.held = not self.held
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB if self.held else fcntl.LOCK_UN)
            if self.held:
                self.f.truncate(0)
                self.f.write(f"{self.who} pid 4242\n")
                self.f.flush()

    def is_set(self) -> bool:  # the poll's stop event
        return self.now >= self.until

    def wait(self, s: float) -> bool:
        self.sleep(s)
        return self.is_set()

    def poll(self, period: float) -> sensors.Poll:
        poll = sensors.Poll()
        with mock.patch.object(sensors, "time", self), mock.patch.object(captures, "time", self), self.f:
            captures.poll_hsc(sensors.Bmc(), poll, self, period)
        return poll


class TestPoll(SensorCase):
    def test_busbar_judges_the_captures_poller(self):
        self.assertIs(busbar.poll_hsc, captures.poll_hsc)
        self.assertFalse(hasattr(sensors, "poll_hsc"))

    def test_poll_gets_the_lock_between_other_holders(self):
        """Others' short holds (the brick reads, another tool) delay the poll by less than a period."""
        poll = Clock(lambda t: round(t * 1000) % 30 < 20, "other tool", 1.0).poll(0.1)  # 20 ms holds, 10 ms apart
        self.assertEqual(poll.gaps, [])
        self.assertTrue(poll.steps["start"].peak_a)

    def test_a_long_hold_is_logged_naming_its_holder(self):
        poll = Clock(lambda t: t < 0.5, "caller", 0.8).poll(0.05)
        self.assertTrue(poll.gaps)
        self.assertIn("caller pid 4242", poll.gaps[0])

    def test_a_slow_read_with_no_holder_does_not_blame_the_lock(self):
        clock, real, n = Clock(lambda t: False, "caller", 0.8), captures.read_hsc, []

        def slow(*a, **k):
            n.append(1)
            if len(n) == 5:  # one read answers 0.3 s late
                clock.sleep(0.3)
            return real(*a, **k)

        with mock.patch.object(captures, "read_hsc", slow):
            poll = clock.poll(0.05)
        self.assertEqual(len(poll.gaps), 1, poll.gaps)
        self.assertIn("no other holder seen", poll.gaps[0])
        self.assertNotIn("lock held by", poll.gaps[0])


class TestKillProcessGroup(unittest.TestCase):
    def test_a_descendant_that_ignores_sigterm_is_killed_after_its_leader_exits(self):
        from diag.common import kill_process_group

        pid_file = Path(tempfile.mkdtemp()) / "child"
        child = f"import signal, time, pathlib; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path({str(pid_file)!r}).write_text(str(__import__('os').getpid())); time.sleep(60)"
        p = subprocess.Popen([sys.executable, "-c", f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"], start_new_session=True)  # fmt: skip
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text():
                break
            time.sleep(0.05)
        kill_process_group(p, 0.5)
        pid = int(pid_file.read_text())
        for _ in range(40):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            self.fail("the descendant outlived kill_process_group")


class TestNumericReport(unittest.TestCase):
    def test_a_golden_that_failed_the_cpu_check_is_a_warn(self):
        spec = importlib.util.spec_from_file_location("numeric_report", SUITE_DIR / "galaxy" / "numeric_report.py")
        nr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nr)
        f = Path(tempfile.mkdtemp()) / "try1.json"
        chip = {"pci": "0000:81:00.0", "ubb": 3, "dev": 0, "checks": 4, "mismatched": 0}
        for ok, want in ((True, 0), (False, 1)):
            golden = {"0": {"cpu_ok": ok, "cpu_pcc": 0.99 if ok else 0.1, "cpu_max_abs_err": 9.0}}
            f.write_text(
                json.dumps({"numeric": {"enabled": True, "checks": 4, "chips": {"0": chip}, "golden": golden}})
            )
            warns = [ln for ln in nr.lines([str(f)]) if ln.startswith("NUMERIC WARN try1: act0 golden failed")]
            self.assertEqual(len(warns), want, nr.lines([str(f)]))


if __name__ == "__main__":
    unittest.main()
