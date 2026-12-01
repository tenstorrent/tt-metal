#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The end open after the end reset, on a fake sysfs and a fake opener: no device is opened."""

from __future__ import annotations

import contextlib
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from dataclasses import asdict

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(SUITE_DIR / "diag"))

from diag import aer, end_open, resets  # noqa: E402
from diag.end_open import END_FABRIC, END_RESET, judge_open, open_cmd, run_end_open  # noqa: E402
from diag.galaxy import format_bdf  # noqa: E402
from diag.model import FAIL, PASS, SKIP, WARN, Check, Phase  # noqa: E402
from diag.verdict import verdict_lines  # noqa: E402
from test_diag_resets import drop_tray, fake_sysfs  # noqa: E402

CHIP = "0000:46:00.0 (UBB2/U6)"
OK = "2026-11-29 10:00:00 end open opened 4x8, gathered and closed in 31.2 s\n"


class TestJudgeOpen(unittest.TestCase):
    def setUp(self):
        self.aux = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.aux, True)
        self.root = self.aux / "sysfs"
        fake_sysfs(self.root)
        self.chip = format_bdf(resets.EXPECTED_BDFS[13])  # device id 13 is the 14th chip: 0000:46:00.0

    def test_a_clean_open_passes(self):
        c = judge_open(0, OK, False, 370)
        self.assertEqual((c.name, c.status, c.ip), (END_FABRIC, PASS, "eth"))

    def test_a_hang_fails_and_says_so(self):
        c = judge_open(124, "", True, 370)
        self.assertEqual(c.status, FAIL)
        self.assertIn("hung: no exit in 370 s", c.details)

    def test_a_wrong_read_fails_naming_the_chip(self):
        out = f"{CHIP}, mesh r1 c5: NUMERIC FAIL DRAM: 12 words read wrong\n{OK}"
        c = judge_open(0, out, False, 370)
        self.assertEqual(c.status, FAIL)
        self.assertEqual(c.parts, [CHIP])
        self.assertIn("1 chip read(s) wrong", c.details)

    def test_a_wall_that_stopped_early_warns_and_does_not_fail(self):
        c = judge_open(0, "NUMERIC WARN DRAM wall stopped: RuntimeError: x\n" + OK, False, 370)
        self.assertEqual(c.status, WARN)
        self.assertIn("NUMERIC WARN DRAM wall stopped", c.details)
        self.assertEqual(c.data["warn_lines"], ["NUMERIC WARN DRAM wall stopped: RuntimeError: x"])

    def test_a_fail_line_beats_a_wall_warning(self):
        out = "NUMERIC WARN NOC wall stopped: RuntimeError: x\n%s: NUMERIC FAIL DRAM: 3 words read wrong\n" % CHIP
        self.assertEqual(judge_open(0, out + OK, False, 370).status, FAIL)

    def test_a_non_zero_exit_quotes_the_mesh_line(self):
        real = "MESH 4x8 open_mesh_device 4x8: RuntimeError: Device 13: Timed out while waiting for active ethernet core virtual core (0,0) to become active again. Try resetting the board\n"
        c = judge_open(1, "noise\n" + real, False, 370, self.root)
        self.assertEqual(c.status, FAIL)
        self.assertIn("exit 1: " + real.strip(), c.details)
        self.assertTrue(c.data["core_open_timeout"])
        self.assertEqual(c.parts, [self.chip])
        self.assertIn("no output", judge_open(1, "", False, 370).details)

    def test_a_fail_line_chip_and_the_timed_out_chip_are_both_named(self):
        other = format_bdf(resets.EXPECTED_BDFS[2])
        out = (
            f"{other}, mesh r0 c2: NUMERIC FAIL DRAM: 3 words read wrong\n"
            "MESH 4x8 open_mesh_device 4x8: RuntimeError: Device 13: Timed out while waiting for active ethernet core\n"
        )
        c = judge_open(1, out, False, 370, self.root)
        self.assertEqual(c.status, FAIL)
        self.assertEqual(c.parts, sorted([other, self.chip]))

    def test_a_minor_number_gap_does_not_shift_the_device_id(self):
        root = self.aux / "gap"
        for minor, bdf in ((0, "0000:41:00.0"), (2, "0000:42:00.0"), (3, "0000:43:00.0")):
            cls = root / "class" / "tenstorrent" / f"tenstorrent!{minor}"
            (root / "pci" / bdf).mkdir(parents=True)
            cls.mkdir(parents=True)
            (cls / "device").symlink_to(root / "pci" / bdf)
        # UMD numbers the chips in minor order, skipping the gap: Device 2 is the third chip
        out = "Device 2: Timed out while waiting for active ethernet core"
        self.assertEqual(end_open.open_timeout_chips(out, root), [format_bdf("0000:43:00.0")])

    def test_fabric_open_chip_label_maps_through_the_same_gap_numbering(self):
        import fabric_open

        root = self.aux / "gap"
        for minor, bdf in ((0, "0000:41:00.0"), (2, "0000:42:00.0"), (3, "0000:43:00.0")):
            cls = root / "class" / "tenstorrent" / f"tenstorrent!{minor}"
            (root / "pci" / bdf).mkdir(parents=True)
            cls.mkdir(parents=True)
            (cls / "device").symlink_to(root / "pci" / bdf)
        with mock.patch.object(fabric_open, "SYS", root):
            self.assertEqual(fabric_open.chip_label(2, 0, 1), f"{format_bdf('0000:43:00.0')}, mesh r0 c1")


class TestOpenCmd(unittest.TestCase):
    def test_walls_come_from_the_stage_config_and_bound_the_run(self):
        cmd, env, bound = open_cmd(Path("/nonexistent"), {})
        self.assertEqual(
            cmd[1:], [str(SUITE_DIR / "diag" / "fabric_open.py"), "--dbi-wall-s", "10", "--noc-wall-s", "10"]
        )
        self.assertEqual(bound, 380)
        self.assertIn(str(SUITE_DIR), env["PYTHONPATH"])
        cmd, _, bound = open_cmd(Path("/nonexistent"), {"end_dbi_wall_s": 0, "end_noc_wall_s": 30})
        self.assertEqual((cmd[-3:], bound), (["0", "--noc-wall-s", "30"], 390))


class TestRunEndOpen(unittest.TestCase):
    def setUp(self):
        self.aux = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.aux)
        self.root = self.aux / "sysfs"
        fake_sysfs(self.root)
        self.opened, self.resets = [], []

    def _phase(self, reset_status=PASS) -> Phase:
        phase = Phase(name="post_test_reset")
        phase.add(Check(name=resets.POST_TEST_RESET_OK, status=reset_status, details="x"))
        return phase

    def _run(self, phase, rc=0, out=OK, hung=False, dry_run=False, on_open=None, on_reset=None):
        def opener(cmd, env, bound):
            self.opened.append(cmd)
            if on_open:
                on_open()
            return rc, out, hung

        def fake_run(cmd, dry_run=False, **kw):
            self.resets.append(cmd)
            if on_reset:
                on_reset()
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(resets, "run", fake_run), mock.patch.object(
            end_open, "resolve_tt_smi", lambda p: p
        ), contextlib.redirect_stdout(io.StringIO()):
            run_end_open(
                Path("/nonexistent"), {}, phase, "tt-smi", dry_run, self.aux / "logs", sys_root=self.root, opener=opener
            )
        return {c.name: c for c in phase.checks}

    def test_a_clean_open_passes_with_its_aer_window_and_no_more_reset(self):
        got = self._run(self._phase())
        self.assertEqual((got[END_FABRIC].status, got[aer.END_AER].status), (PASS, SKIP))  # no AER files on the fake
        self.assertEqual((len(self.opened), self.resets), (1, []))
        self.assertTrue((self.aux / "logs" / f"{END_FABRIC}.log").is_file())

    def test_a_failed_open_gets_one_more_glx_reset_and_recount(self):
        got = self._run(self._phase(), rc=1, out="MESH 4x8 close_mesh_device: RuntimeError: x\n")
        self.assertEqual(got[END_FABRIC].status, FAIL)
        self.assertEqual(self.resets, [["tt-smi", "-glx_reset"]])
        self.assertEqual(got[END_RESET].status, PASS)

    def test_a_chip_lost_in_the_end_glx_reset_reaches_the_verdict(self):
        phase = self._phase()
        self._run(
            phase, rc=1, out="MESH 4x8 close_mesh_device: RuntimeError: x\n", on_reset=lambda: drop_tray(self.root, "c")
        )
        lost = next(c for c in phase.checks if c.name == END_RESET)
        self.assertEqual(lost.status, FAIL)
        self.assertTrue(lost.parts)
        phase.rollup()
        lines = "\n".join(verdict_lines({"phases": {phase.name: asdict(phase)}}))
        self.assertIn("chip lost on reset", lines)
        self.assertIn(lost.parts[0], lines)

    def test_a_hang_gets_the_reset_too(self):
        self._run(self._phase(), rc=124, out="", hung=True)
        self.assertEqual(self.resets, [["tt-smi", "-glx_reset"]])

    def test_no_open_when_the_end_reset_did_not_pass_or_a_chip_is_missing_or_dry(self):
        for label, phase, kw in (
            ("reset failed", self._phase(FAIL), {}),
            ("dry run", self._phase(), {"dry_run": True}),
        ):
            with self.subTest(label):
                got = self._run(phase, **kw)
                self.assertEqual(got[END_FABRIC].status, SKIP)
                self.assertIn("did not run", got[END_FABRIC].details)
        drop_tray(self.root, "c")
        got = self._run(self._phase())
        self.assertEqual(got[END_FABRIC].status, SKIP)
        self.assertIn("chips missing", got[END_FABRIC].details)
        self.assertEqual((self.opened, self.resets), ([], []), "nothing was opened or reset")

    def test_an_aer_rise_over_the_open_is_its_own_check(self):
        port = next(iter(aer.chip_root_ports(self.root)))
        (self.root / "bus" / "pci" / "devices" / port / "aer_dev_correctable").write_text("RxErr 0\nTOTAL_ERR_COR 0\n")

        def rise():
            (self.root / "bus" / "pci" / "devices" / port / "aer_dev_correctable").write_text(
                "RxErr 4\nTOTAL_ERR_COR 4\n"
            )

        got = self._run(self._phase(), on_open=rise)
        self.assertEqual(got[aer.END_AER].status, WARN)
        self.assertIn("RxErr +4", got[aer.END_AER].details)
        self.assertEqual(got[END_FABRIC].status, PASS)


class TestFabricOpenPatterns(unittest.TestCase):
    """The pattern words and the wrong-read count, on cpu tensors (no device)."""

    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        import fabric_open

        self.torch, self.fo = torch, fabric_open

    def test_patterns_are_seeded_and_no_word_is_a_nan_or_denormal(self):
        a, b = self.fo.pattern_words(self.torch, 3), self.fo.pattern_words(self.torch, 3)
        self.assertTrue(all(bool((x == y).all()) for x, y in zip(a, b)))
        self.assertFalse(bool((a[-1] == self.fo.pattern_words(self.torch, 4)[-1]).all()))
        exponent = (a[-1].to(self.torch.int32) >> 7) & 0xFF
        self.assertTrue(bool(((exponent > 0) & (exponent < 255)).all()))

    def test_wrong_chips_counts_differing_words_per_chip(self):
        want = self.fo.pattern_words(self.torch, 0)[1]
        bad = want.clone()
        bad[0, :3] ^= 1
        got = [want.view(self.torch.bfloat16), bad.view(self.torch.bfloat16)]
        self.assertEqual(self.fo.wrong_chips(self.torch, want, got), {1: 3})


if __name__ == "__main__":
    unittest.main()
