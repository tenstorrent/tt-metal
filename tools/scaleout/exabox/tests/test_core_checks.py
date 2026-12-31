# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The bus-bar load's two checks of every core: galaxy/l1_read.py, galaxy/math_same.py and their galaxy/mesh_check.py."""
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SUITE = Path(__file__).resolve().parents[1] / "health_check_test_suite"
sys.path[:0] = [str(SUITE), str(SUITE / "galaxy")]

import l1_read  # noqa: E402
import math_same  # noqa: E402
import mesh_check  # noqa: E402
from diag.busbar import PART_WARN_LINE  # noqa: E402
from diag.end_open import FAIL_LINE  # noqa: E402

BDFS = ["0000:01:00.0", "0000:c2:00.0"]
CORES = [(0, 0), (1, 0), (2, 0)]


def l1(n, hits=0, weak=0, filled=0, single=0, double=0, row=0xFFFF, banks=0):
    return [n + 1, 100, hits, weak, filled, single, double, row, banks, 2 | 3 << 6] + [0] * 6


def run(module, launch, cls, wall_s=0.0):
    """module.check() on two chips of three cores with *launch* in place of the device: (failed chips, output, error)"""
    out, bad, err = io.StringIO(), None, None
    fake = mock.Mock(launch=launch)
    with mock.patch.object(module, cls, return_value=fake), contextlib.redirect_stdout(out):
        try:
            bad = module.check(None, None, BDFS, wall_s, lambda what: None)
        except RuntimeError as e:
            err = e
    return bad, out.getvalue(), err


class L1Read(unittest.TestCase):
    def check(self, errors, wall_s=0.0):
        """errors: {launch: words of chip 1, core 1,0}"""
        self.launches = []

        def launch(n, ms):
            self.launches.append(n)
            self.ms = ms
            return {(c, xy): errors.get(n, l1(n)) if (c, xy) == (1, (1, 0)) else l1(n) for c in (0, 1) for xy in CORES}

        return run(l1_read, launch, "Read", wall_s)

    def test_clean(self):
        bad, out, err = self.check({})
        self.assertEqual((bad, err, len(self.launches)), (set(), None, 4))
        self.assertIsNone(FAIL_LINE.search(out) or PART_WARN_LINE.search(out))

    def test_an_error_at_a_rewritten_row_fails_and_names_chip_tray_and_core(self):
        bad, out, _ = self.check({1: l1(1, hits=2, weak=1, single=2, row=7, banks=1 << 5)})
        self.assertEqual(bad, {BDFS[1]})
        self.assertIn("L1 ECC FAIL c2:00.0 (tray 3): core 1,0 (noc0 2-3): single-bit 2, double-bit 0 in 2 of 400", out)
        self.assertIn("; bank 5 row 7", out)
        self.assertRegex(out, FAIL_LINE)

    def test_one_error_is_a_warn_and_gets_two_more_rounds(self):
        bad, out, _ = self.check({1: l1(1, hits=1, single=1, row=7, banks=1)})
        self.assertEqual((bad, len(self.launches)), (set(), 12))
        self.assertRegex(out, PART_WARN_LINE)
        self.assertIsNone(FAIL_LINE.search(out))

    def test_the_same_row_in_a_later_launch_fails(self):
        once = {n: l1(n, hits=1, single=1, row=7, banks=1) for n in (1, 5)}
        self.assertEqual(self.check(once)[0], {BDFS[1]})

    def test_two_errors_in_the_buffer_fail_at_any_row_and_outside_it_warn(self):
        rows = lambda filled: {
            n: l1(n, hits=1, filled=filled, single=1, row=7 + n, banks=1) for n in (0, 1)
        }  # noqa: E731
        self.assertEqual(self.check(rows(1))[0], {BDFS[1]})
        self.assertEqual(self.check(rows(0))[0], set())

    def test_a_long_run_has_launches_of_3_s_at_most(self):
        self.check({}, wall_s=60.0)
        self.assertEqual((len(self.launches), self.ms), (20, 3000))

    def test_what_was_found_before_an_error_of_the_program_is_printed(self):
        bad, out, err = self.check({0: l1(0, hits=2, weak=1, row=7), 1: [0] * 16})
        self.assertEqual(err.failed, {BDFS[1]})
        self.assertIn("L1 ECC FAIL c2:00.0 (tray 3)", out)


class MathSame(unittest.TestCase):
    def check(self, wrong):
        """wrong: {(chip, core): changed words}"""

        def launch(n, rounds):
            good = {math_same.ROUNDS: rounds, math_same.HASH: 11, math_same.INPUTS: 22, math_same.LAUNCH: n}
            words = lambda k: {**dict.fromkeys(range(16), 0), **good, **wrong.get(k, {})}  # noqa: E731
            return {(c, xy): words((c, xy)) for c in (0, 1) for xy in CORES}

        return run(math_same, launch, "Stress")

    def test_clean(self):
        bad, out, err = self.check({})
        self.assertEqual((bad, err), (set(), None))
        self.assertIsNone(FAIL_LINE.search(out) or PART_WARN_LINE.search(out))

    def test_a_wrong_result_names_chip_tray_core_and_place(self):
        bits = {math_same.BAD_ROUNDS: 3, math_same.BAD_WORDS: 1, math_same.INDEX: 777, math_same.GOT: 1}
        bad, out, _ = self.check({(1, (2, 0)): bits})
        self.assertEqual(bad, {BDFS[1]})
        self.assertIn("NUMERIC FAIL c2:00.0 (tray 3): same matmul on every core: core 2,0 3 of 40 results wrong", out)
        self.assertIn("word 777: got 0x00000001", out)

    def test_other_first_result_wrong_inputs_and_too_few_results(self):
        for words, what in (
            ({math_same.HASH: 12}, "core 0,0 40 of 40 results wrong, seed 4, stride 1: already its first result"),
            ({math_same.HASH: 12, math_same.INPUTS: 1}, "not its math"),
            ({math_same.ROUNDS: 5}, "handed over 5 of 40 results"),
        ):
            with self.subTest(what):
                bad, out, _ = self.check({(0, (0, 0)): words})
                self.assertEqual(bad, {BDFS[0]})
                self.assertIn(what, out)

    def test_no_chip_is_judged_when_the_cores_do_not_agree(self):
        bad, out, err = self.check({(c, xy): {math_same.HASH: c * 10 + xy[0]} for c in (0, 1) for xy in CORES})
        self.assertIn("no chip judged", str(err))
        self.assertIsNone(FAIL_LINE.search(out))


class Main(unittest.TestCase):
    def run_main(self, check):
        """main() with a mesh of metal ids 1, 0: (exit code, output, whether it closed the mesh)"""
        with tempfile.TemporaryDirectory() as tmp:
            text = "arch: x\nchip_pci_bdfs:\n   0: 0000:c2:00.0\n   1: 0000:01:00.0\nother:\n   2: 0000:03:00.0\n"
            (Path(tmp) / "cluster.yaml").write_text(text)
            ttnn = mock.MagicMock()
            ttnn.cluster.serialize_cluster_descriptor.return_value = str(Path(tmp) / "cluster.yaml")
            ttnn.open_mesh_device.return_value.get_device_ids.return_value = [1, 0]
            out, beat = io.StringIO(), Path(tmp) / "beat"
            with mock.patch.dict(sys.modules, ttnn=ttnn), mock.patch.object(mesh_check, "stop_signal"):
                with mock.patch.object(mesh_check.os, "_exit", side_effect=sys.exit), mock.patch("traceback.print_exc"):
                    with contextlib.redirect_stdout(out):
                        try:
                            code = mesh_check.main("L1 ECC", check, "doc", ["--beat", str(beat)])
                        except SystemExit as e:
                            code = e.code
            self.assertTrue(beat.exists())
        return code, out.getvalue()

    def test_exit_code_and_chip_order(self):
        seen = []
        check = lambda ttnn, mesh, bdfs, wall_s, beat: seen.append(bdfs) or {bdfs[0]}  # noqa: E731
        self.assertEqual(self.run_main(check)[0], 4)
        self.assertEqual(seen, [BDFS])
        self.assertEqual(self.run_main(lambda *a: set())[0], 0)

    def test_a_stuck_chip_is_a_hang_that_names_it(self):
        code, out = self.run_main(mock.Mock(side_effect=mesh_check.Stuck(1)))
        self.assertEqual(code, 3)
        self.assertIn("NOC FAIL c2:00.0 (tray 3)", out)
        self.assertIn("\nHANG EXIT c2:00.0 (tray 3)", out)

    def test_a_core_the_firmware_halted_is_a_fail_that_names_it(self):
        for why in ("an L1 double-bit error at bank 3 row 9 (L1 0x1260)", "an unexpected IRQ 3"):
            halt = f"Chip 0 core 1-2: BRISC halted on {why}"
            code, out = self.run_main(mock.Mock(side_effect=RuntimeError(f"TT_THROW: {halt}")))
            self.assertEqual(code, 4)
            self.assertIn(f"L1 ECC FAIL c2:00.0 (tray 3): {halt}", out)

    def test_another_error_is_a_warn_not_a_fail(self):
        code, out = self.run_main(mock.Mock(side_effect=RuntimeError("no kernel")))
        self.assertEqual(code, 0)
        self.assertRegex(out, PART_WARN_LINE)
        self.assertIsNone(FAIL_LINE.search(out))


class Words(unittest.TestCase):
    def test_the_first_late_chip_is_the_stuck_one(self):
        release = mesh_check.threading.Event()
        ttnn = mock.MagicMock()
        ttnn.MeshCoordinate.side_effect = lambda r, c: c
        ttnn.MeshCoordinateRange.side_effect = lambda a, b: a
        ttnn.record_event.side_effect = lambda mesh, device_range: device_range
        ttnn.event_synchronize.side_effect = lambda e: release.wait() and None if e >= 2 else None
        try:
            with mock.patch.object(mesh_check, "DONE_S", 0.2), self.assertRaises(mesh_check.Stuck) as e:
                mesh_check.words(ttnn, types.SimpleNamespace(shape=(1, 4)), None)
        finally:
            release.set()
        self.assertEqual(e.exception.args, (2,))


if __name__ == "__main__":
    unittest.main()
