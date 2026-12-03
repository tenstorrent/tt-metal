#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The links stage's pair test and sweep, on a fake link map, fake sysfs and fake pair processes: no device is opened."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR))
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(SUITE_DIR / "diag"))

from diag import links  # noqa: E402
from diag.links import LINKS_PAIR, LINKS_SWEEP, SweepSkipped, pair_test, pairs, run_links, umd_index  # noqa: E402
from diag.model import FAIL, PASS, SKIP, Check, Phase  # noqa: E402
from tiers import TIERS, select_stages, stage_config  # noqa: E402

BDFS = {0: "0000:01:00.0", 1: "0000:02:00.0", 2: "0000:03:00.0", 3: "0000:04:00.0"}


def k4(channels_per_pair: int = 1) -> dict:
    """Four chips, every two linked by *channels_per_pair* channels: {chip: {channel: [remote chip, remote channel]}}."""
    out: dict = {c: {} for c in BDFS}
    for a in BDFS:
        for b in BDFS:
            if a != b:
                for i in range(channels_per_pair):
                    out[a][b * 4 + i] = [b, a * 4 + i]
    return out


def fake_sys(bdfs: list[str]) -> Path:
    """A sysfs with a tt-kmd node under each of *bdfs*."""
    root = Path(tempfile.mkdtemp())
    for b in bdfs:
        d = root / "bus/pci/devices" / b / "tenstorrent"
        d.mkdir(parents=True)
        (d / "tenstorrent!0").touch()
    return root


class FakeProc:
    """A pair process that ends with *rc*, or hangs when rc is None."""

    def __init__(self, rc):
        self.rc = rc
        self.killed = False

    def wait(self, timeout=None):
        if self.rc is None and not self.killed:
            raise subprocess.TimeoutExpired("fabric_repro", timeout)
        return self.rc

    def poll(self):
        return None if self.rc is None and not self.killed else self.rc


class PairRun:
    """Patches the pair start and the kill: *rcs* maps a pair's label to its exit code (default 0)."""

    def __init__(self, rcs=None):
        self.rcs, self.started, self.indices, self.procs = rcs or {}, [], {}, []

    def start(self, d, lab, idx, seconds, tt_metal):
        self.started.append(lab)
        self.indices[lab] = idx
        p = FakeProc(self.rcs.get(lab, 0))
        self.procs.append(p)
        return p

    def __enter__(self):
        def kill(p, grace):
            p.killed = True

        self.patches = [
            mock.patch.object(links, "_start_pair", self.start),
            mock.patch.object(links, "kill_process_group", kill),
        ]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *a):
        for p in self.patches:
            p.stop()


def disc(link_map=None) -> dict:
    return {"bdfs": dict(BDFS), "links": k4() if link_map is None else link_map}


class TestPairs(unittest.TestCase):
    def test_every_linked_pair_is_in_one_round_and_no_chip_twice_in_a_round(self):
        rounds = pairs(k4())
        edges = [(a, b) for r in rounds for a, b, _ in r]
        self.assertEqual(sorted(edges), [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        for r in rounds:
            chips = [c for a, b, _ in r for c in (a, b)]
            self.assertEqual(len(chips), len(set(chips)))
        self.assertEqual(len(rounds), 3)  # K4 colours in three perfect matchings

    def test_a_pair_carries_its_channels_on_the_lower_chip(self):
        links_map = {0: {3: [1, 7], 5: [1, 9]}, 1: {7: [0, 3], 9: [0, 5]}}
        self.assertEqual(pairs(links_map), [[(0, 1, [3, 5])]])


class TestUmdIndex(unittest.TestCase):
    def test_a_chip_without_a_node_has_no_index(self):
        root = fake_sys(["0000:01:00.0"])
        self.assertIsNone(umd_index(["0000:01:00.0", "0000:02:00.0"], root))

    def test_the_index_is_the_rank_among_tt_kmd_nodes_by_address(self):
        root = fake_sys(["0000:04:00.0", "0000:01:00.0", "0000:03:00.0"])
        self.assertEqual(umd_index(["0000:03:00.0", "04:00.0"], root), [1, 2])


class TestPairTest(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.sys = fake_sys(list(BDFS.values()))

    def run_pairs(self, rcs=None, link_map=None, **kw):
        phase = Phase(name="links")
        with PairRun(rcs) as run:
            failed = pair_test(phase, self.out, LINKS_PAIR, 10, disc(link_map), Path("/tt"), sys_root=self.sys, **kw)
        return phase.checks[0], failed, run

    def test_clean_pairs_pass_and_each_runs_on_its_own_two_chips(self):
        c, failed, run = self.run_pairs()
        self.assertFalse(failed)
        self.assertEqual((c.name, c.status, c.parts), (LINKS_PAIR, PASS, []))
        self.assertEqual(len(run.started), 6)
        self.assertEqual(run.indices["01:00.0-02:00.0"], [0, 1])
        self.assertEqual(run.indices["03:00.0-04:00.0"], [2, 3])

    def test_a_crash_traceback_is_a_setup_error_not_a_link_fault(self):
        logs = {
            "a kernel build error": (
                "FAILED tests/ttnn/unit_tests/operations/ccl/test_all_gather_fabric2d.py::test_all_gather - "
                "RuntimeError: TT_THROW @ tt_metal/impl/jit_build/build.cpp: tt::exception\n"
                "fatal error: tt_metal/fabric/hw/inc/router_init.hpp: No such file or directory",
                "router_init.hpp",
            ),
            "a missing module": (
                "Traceback (most recent call last):\n"
                '  File "/opt/ttnn/galaxy/fabric_repro.py", line 12, in <module>\n'
                "    import ttnn\n"
                "ModuleNotFoundError: No module named 'ttnn'",
                "ttnn",
            ),
        }
        for what, (log, named) in logs.items():

            def start(d, lab, idx, seconds, tt_metal, log=log):
                (d / f"{lab}.log").write_text(log)
                return FakeProc(1)

            with self.subTest(what), mock.patch.object(links, "_start_pair", start):
                phase = Phase(name="links")
                failed = pair_test(phase, self.out, LINKS_PAIR, 10, disc(), Path("/tt"), sys_root=self.sys)
                c = phase.checks[0]
                self.assertFalse(failed)
                self.assertEqual((c.status, c.parts, c.cause, c.repair), (SKIP, [], "", ""))
                self.assertIn(named, c.data["setup_error"])
                self.assertEqual(c.data["failed"], [])

    def test_a_ccl_error_beside_a_setup_line_is_still_a_link_fault(self):
        log = "ModuleNotFoundError: No module named 'extra'\nTimed out while waiting for active ethernet core"

        def start(d, lab, idx, seconds, tt_metal):
            (d / f"{lab}.log").write_text(log)
            return FakeProc(1)

        phase = Phase(name="links")
        with mock.patch.object(links, "_start_pair", start):
            failed = pair_test(phase, self.out, LINKS_PAIR, 10, disc(), Path("/tt"), sys_root=self.sys)
        self.assertTrue(failed)
        self.assertEqual(phase.checks[0].status, FAIL)
        self.assertNotIn("setup_error", phase.checks[0].data)

    def test_a_data_mismatch_fails_naming_the_pair_and_both_chips(self):
        c, failed, _ = self.run_pairs({"02:00.0-03:00.0": 4})
        self.assertTrue(failed)
        self.assertEqual(c.status, FAIL)
        self.assertIn("02:00.0-03:00.0", c.details)
        self.assertIn("data mismatch", c.details)
        self.assertEqual(len(c.parts), 2)
        self.assertEqual([f["why"] for f in c.data["failed"]], ["data mismatch"])
        self.assertEqual(len(c.data["failed"][0]["ends"]), 1)

    def test_a_hung_pair_fails_as_hung_and_is_killed(self):
        c, failed, run = self.run_pairs({"01:00.0-03:00.0": None})
        self.assertTrue(failed)
        self.assertIn("hung", c.details)
        self.assertTrue(any(p.killed for p in run.procs))

    def test_a_chip_without_a_device_node_fails_its_pairs_unopened(self):
        sys_root = fake_sys([b for n, b in BDFS.items() if n != 3])
        phase = Phase(name="links")
        with PairRun() as run:
            pair_test(phase, self.out, LINKS_PAIR, 10, disc(), Path("/tt"), sys_root=sys_root)
        c = phase.checks[0]
        self.assertEqual(c.status, FAIL)
        self.assertIn("no tt-kmd node on 04:00.0", c.details)
        self.assertEqual(len(run.started), 3)  # the three pairs not touching chip 3


class TestSweepCap(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp())

    def run_capped(self, cap_s):
        """K4 is three rounds; each round takes 10 s on a fake clock."""
        clock = [0.0]
        rounds_run = []

        def fake_round(d, r, disc_, seconds, tt_metal, sys_root):
            rounds_run.append(r)
            clock[0] += 10
            return []

        phase = Phase(name="links")
        with mock.patch.object(links, "_round", fake_round), mock.patch.object(
            links.time, "monotonic", lambda: clock[0]
        ):
            pair_test(phase, self.out, LINKS_SWEEP, 10, disc(), Path("/tt"), cap_s=cap_s)
        return phase.checks[0], rounds_run

    def test_no_round_starts_past_the_cap_and_the_rest_are_reported_not_reached(self):
        c, rounds_run = self.run_capped(15)
        self.assertEqual(len(rounds_run), 2)
        self.assertEqual(c.status, SKIP)
        self.assertEqual(len(c.data["not_reached"]), 2)
        self.assertIn("2 of 6 pairs not reached in the 15 s cap", c.details)


class TestMaxRounds(unittest.TestCase):
    def run_rounds(self, max_rounds):
        rounds_run, phase = [], Phase(name="links")

        def fake_round(d, r, disc_, seconds, tt_metal, sys_root):
            rounds_run.append(r)
            return []

        with mock.patch.object(links, "_round", fake_round):
            pair_test(phase, Path(tempfile.mkdtemp()), LINKS_SWEEP, 10, disc(), Path("/tt"), max_rounds=max_rounds)
        return phase.checks[0], rounds_run

    def test_max_rounds_runs_the_first_rounds_only_and_the_pairs_left_are_not_a_gap(self):
        c, rounds_run = self.run_rounds(1)
        self.assertEqual((len(rounds_run), c.status, c.data["not_reached"]), (1, PASS, []))
        c, rounds_run = self.run_rounds(None)
        self.assertEqual(len(rounds_run), 3)  # K4 is three rounds

    def test_run_links_passes_it_to_the_pair_test(self):
        with PairRun() as run:
            run_links(
                Path("/tt"),
                Phase(name="links"),
                Path(tempfile.mkdtemp()),
                10,
                300,
                False,
                lambda: [],
                False,
                fake_sys(list(BDFS.values())),
                lambda _: disc(),
                max_rounds=1,
            )
        self.assertEqual(len(run.started), 2)  # one round of K4 is two pairs


class TestRunLinks(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.sys = fake_sys(list(BDFS.values()))

    def run_stage(self, rcs=None, link_fault=False, reset=lambda: [], sweep_s=300, dry_run=False):
        phase, resets = Phase(name="links"), []

        def do_reset():
            resets.append(1)
            return reset()

        with PairRun(rcs) as run:
            run_links(
                Path("/tt"), phase, self.out, 10, sweep_s, link_fault, do_reset, dry_run, self.sys, lambda _: disc()
            )
        return {c.name: c for c in phase.checks}, resets, run

    def test_a_clean_stage_does_not_sweep_or_reset(self):
        checks, resets, _ = self.run_stage()
        self.assertEqual(list(checks), [LINKS_PAIR])
        self.assertEqual((checks[LINKS_PAIR].status, resets), (PASS, []))

    def test_a_failed_pair_resets_then_sweeps(self):
        checks, resets, run = self.run_stage({"01:00.0-02:00.0": 4})
        self.assertEqual((checks[LINKS_PAIR].status, len(resets), checks[LINKS_SWEEP].status), (FAIL, 1, FAIL))
        self.assertEqual(len(run.started), 12)  # the pair test, then the sweep's pairs again

    def test_no_reset_route_runs_the_sweep_without_a_reset(self):
        checks, resets, run = self.run_stage({"01:00.0-02:00.0": 4}, reset=lambda: None)
        self.assertEqual(len(resets), 1)  # tried: no route
        self.assertEqual(checks[LINKS_SWEEP].status, FAIL)
        self.assertEqual(len(run.started), 12)

    def test_chips_still_missing_after_the_reset_end_the_sweep(self):
        checks, _, run = self.run_stage({"01:00.0-02:00.0": 4}, reset=lambda: ["0000:03:00.0 (UBB1/U2)"])
        self.assertEqual(checks[LINKS_SWEEP].status, SKIP)
        self.assertEqual(checks[LINKS_SWEEP].parts, ["0000:03:00.0 (UBB1/U2)"])
        self.assertIn("1 chip(s) missing after tt-smi -glx_reset", checks[LINKS_SWEEP].details)
        self.assertEqual(len(run.started), 6)

    def test_a_refused_reset_gate_skips_the_sweep(self):
        def refused():
            raise SweepSkipped("reset cannot run: a job holds the device")

        checks, resets, run = self.run_stage({"01:00.0-02:00.0": 4}, reset=refused)
        self.assertEqual((checks[LINKS_SWEEP].status, len(run.started)), (SKIP, 6))
        self.assertIn("a job holds the device", checks[LINKS_SWEEP].details)

    def test_a_zero_sweep_cap_turns_the_sweep_off(self):
        checks, resets, _ = self.run_stage({"01:00.0-02:00.0": 4}, sweep_s=0)
        self.assertEqual((list(checks), resets), ([LINKS_PAIR], []))

    def test_a_dry_run_resets_and_opens_nothing(self):
        checks, resets, run = self.run_stage(link_fault=True, dry_run=True)
        self.assertEqual((resets, run.started), ([], []))
        self.assertEqual({c.status for c in checks.values()}, {SKIP})

    def test_a_failed_discovery_is_one_failed_check(self):
        phase = Phase(name="links")

        def boom(_):
            raise subprocess.CalledProcessError(1, "python")

        run_links(Path("/tt"), phase, self.out, 10, 300, False, lambda: [], False, self.sys, boom)
        self.assertEqual([(c.name, c.status) for c in phase.checks], [(LINKS_PAIR, FAIL)])
        self.assertIn("UMD discovery failed", phase.checks[0].details)


class TestStartPair(unittest.TestCase):
    def start(self, env, tt_metal):
        out = Path(tempfile.mkdtemp())
        with mock.patch.dict(os.environ, env), mock.patch.object(links.subprocess, "Popen") as popen:
            links._start_pair(out, "p0", [3, 5], 10, tt_metal)
        return popen.call_args

    def test_pair_runs_from_the_wheel_not_the_tree_without_kernel_sources(self):
        """As 66874 did: this python, cwd = galaxy/, the wheel's own kernels; a tree with no kernel sources is unused."""
        tree = Path(tempfile.mkdtemp())  # a checkout with no router_init.hpp anywhere
        call = self.start({"TT_METAL_HOME": str(tree), "TT_METAL_RUNTIME_ROOT": str(tree)}, tree)
        kw, argv = call.kwargs, call.args[0]
        self.assertEqual(list(tree.rglob("router_init.hpp")), [])
        self.assertEqual(kw["cwd"], str(links.GALAXY_DIR))
        self.assertEqual(argv[0], sys.executable)
        self.assertEqual(Path(argv[1]), links.GALAXY_DIR / "fabric_repro.py")
        self.assertNotIn("TT_METAL_HOME", kw["env"])
        self.assertNotIn("TT_METAL_RUNTIME_ROOT", kw["env"])
        self.assertEqual(kw["env"]["TT_VISIBLE_DEVICES"], "3,5")

    def test_an_installed_runtime_root_is_kept(self):
        tree, wheel = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        env = self.start({"TT_METAL_RUNTIME_ROOT": str(wheel)}, tree).kwargs["env"]
        self.assertEqual(env["TT_METAL_RUNTIME_ROOT"], str(wheel))


class TestRunnerWiring(unittest.TestCase):
    """diag_runner's links phase: the bus-bar link fault that arms the sweep, and its reset."""

    def run_with(self, busbar_checks, reset_checks=(), recount=("32", []), cfg='{"pair_s": 3}'):
        import diag_runner
        from test_diag_tiers import run_weekly

        seen = {}

        def busbar(tt_metal, steps, phase, *a, **kw):
            for c in busbar_checks:
                phase.add(c)

        def links_stage(tt_metal, phase, out, pair_s, sweep_s, link_fault, reset, dry_run, max_rounds=None):
            seen.update(link_fault=link_fault, pair_s=pair_s, max_rounds=max_rounds)
            try:  # the stage's own call, while the fakes are in place
                seen["missing"] = reset()
            except SweepSkipped as e:
                seen["skipped"] = str(e)

        def reset_loop(tt_smi, plan, phase, dry_run, **kw):
            seen["reset_name"] = kw["name"]
            for c in reset_checks:
                phase.add(c)

        with mock.patch.object(diag_runner, "run_busbar", busbar), mock.patch.object(
            diag_runner, "run_links", links_stage
        ), mock.patch.object(diag_runner, "reset_loop", reset_loop), mock.patch.object(
            diag_runner, "resolve_tt_smi", lambda p: "tt-smi"
        ), mock.patch.object(
            diag_runner, "recount_chips", lambda: recount
        ):
            run_weekly(stage_config=stage_config(cfg))
        return seen

    def test_a_setup_error_is_not_an_overall_pass(self):
        from diag.model import setup_error
        from diag_runner import overall_status

        def report(*checks):
            return {"phases": {"busbar": {"status": "SKIP", "gates": True, "checks": [asdict(c) for c in checks]}}}

        self.assertEqual(overall_status(report(setup_error("busbar_burst1", "didt could not run"))), "WARN")
        self.assertEqual(overall_status(report()), "PASS")

    def test_a_failed_bus_bar_link_check_arms_the_sweep(self):
        for name, fault in (("busbar_link_fault", True), ("busbar_hang", True), ("busbar_uv", False)):
            seen = self.run_with([Check(name=name, status=FAIL, details="x", ip="eth")])
            self.assertEqual((seen["link_fault"], seen["pair_s"]), (fault, 3), name)
        self.assertFalse(self.run_with([])["link_fault"])

    def test_a_smoke_run_limits_the_pair_test_to_its_first_round(self):
        self.assertIsNone(self.run_with([])["max_rounds"])
        self.assertEqual(self.run_with([], cfg='{"pair_s": 3, "smoke": true}')["max_rounds"], 1)

    def test_the_sweep_reset_has_its_own_check_name_and_returns_the_missing_chips(self):
        seen = self.run_with([], recount=("31", ["0000:03:00.0"]))
        self.assertEqual(seen["missing"], ["0000:03:00.0"])
        self.assertEqual(seen["reset_name"], "reset_links_glx")

    def test_a_refused_reset_gate_skips_the_sweep(self):
        seen = self.run_with(
            [], [Check(name="reset_links_glx", status=SKIP, details="reset cannot run: busy", ip="other")]
        )
        self.assertEqual((seen["skipped"], "missing" in seen), ("reset cannot run: busy", False))


class TestStageWiring(unittest.TestCase):
    def test_the_links_stage_runs_in_the_tiers_with_a_bus_bar_and_follows_it(self):
        self.assertTrue(all(TIERS[t].links for t in ("daily", "weekly", "full")))
        self.assertFalse(TIERS["flash"].links)
        t = select_stages(TIERS["weekly"], "reset,busbar,links")
        self.assertTrue(t.links and t.load_mode)
        self.assertFalse(select_stages(TIERS["weekly"], "reset,busbar").links)
        self.assertTrue(select_stages(TIERS["weekly"], "links").links)
        with self.assertRaises(ValueError):
            select_stages(TIERS["weekly"], "links,busbar")

    def test_pair_s_and_sweep_s_are_numbers(self):
        self.assertEqual(stage_config('{"pair_s": 5, "sweep_s": 0}'), {"pair_s": 5, "sweep_s": 0})
        for bad in ('{"pair_s": "5"}', '{"sweep_s": -1}', '{"pair_s": true}'):
            with self.assertRaises(ValueError, msg=bad):
                stage_config(bad)


if __name__ == "__main__":
    unittest.main()
