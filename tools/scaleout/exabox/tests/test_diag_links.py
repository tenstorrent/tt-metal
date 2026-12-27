#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The links stage's pair test and sweep, on a fake link map, fake sysfs and fake pair processes: no device is opened."""

from __future__ import annotations

import json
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
from diag.galaxy import UBB_ETH_PORTS, expected_bdf  # noqa: E402
from diag.links import (
    LINKS_PAIR,
    LINKS_SWEEP,
    SweepSkipped,
    cable_check,
    layout,
    load_cabling,
    pair_test,
    pairs,
    run_links,
    umd_index,
)  # noqa: E402
from diag.model import FAIL, PASS, SKIP, WARN, Check, Phase  # noqa: E402
from diag.stage_config import stage_config  # noqa: E402
from tiers import TIERS, select_stages  # noqa: E402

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


P13, P12 = [[1, 3], [2, 4]], [[1, 2], [3, 4]]
# Neutral layouts: ports 9 and 13 close a ring; ports 10 and 14 do not.
LAYOUTS = [
    {"name": "a", "cables": {"9": P13, "13": P13, "10": P12, "14": P12}, "ring": [9, 13]},
    {"name": "b", "cables": {"9": P12, "13": P12, "10": P13, "14": P13}, "ring": [9, 13]},
]


def cable_disc(up) -> dict:
    """Trays 1-4 with ASICs 3, 4, 7, 8 each; *up* is a list of (port, tray, tray) cables seen on both lanes."""
    ids = {(t, a): i for i, (t, a) in enumerate((t, a) for t in (1, 2, 3, 4) for a in (3, 4, 7, 8))}
    links: dict = {i: {} for i in ids.values()}
    for p, a, b in up:
        for asic, ch in UBB_ETH_PORTS[("QSFP_DD", p)]:
            links[ids[(a, asic)]][ch] = [ids[(b, asic)], ch]
            links[ids[(b, asic)]][ch] = [ids[(a, asic)], ch]
    return {"bdfs": {i: expected_bdf(t, a) for (t, a), i in ids.items()}, "links": links}


class TestCableCheck(unittest.TestCase):
    ALL = [(p, a, b) for p, ps in ((9, P13), (13, P13), (10, P12), (14, P12)) for a, b in ps]

    def check(self, up, layouts=LAYOUTS):
        return cable_check(cable_disc(up), layouts)

    def test_every_cable_of_the_layout_up_is_a_pass(self):
        c = self.check(self.ALL)
        self.assertEqual((c.status, c.data["layout"], c.data["missing"]), (PASS, "a", []))

    def test_a_missing_cable_is_a_warn_naming_both_ends(self):
        c = self.check([k for k in self.ALL if k != (14, 3, 4)])
        self.assertEqual(c.status, WARN)
        (m,) = c.data["missing"]
        self.assertEqual((m["port"], m["trays"], m["ring"]), (14, [3, 4], False))
        a, b = m["ends"][0]["a"], m["ends"][0]["b"]
        self.assertEqual((a["tray"], a["asic"], a["port"], a["bdf"]), (3, 7, "QSFP P14", "0000:c7:00.0"))
        self.assertEqual((b["tray"], b["asic"], b["bdf"]), (4, 7, "0000:87:00.0"))
        self.assertEqual(len(c.data["link_ends"]), 2)  # both lanes of the port

    def test_a_missing_cable_on_a_ring_port_is_a_fail(self):
        c = self.check([k for k in self.ALL if k != (9, 1, 3)])
        self.assertEqual((c.status, [m["port"] for m in c.data["missing"]]), (FAIL, [9]))

    def test_a_missing_ring_cable_on_an_unconfirmed_layout_is_a_warn_not_judged(self):
        c = self.check([k for k in self.ALL if k != (9, 1, 3)], [{**LAYOUTS[0], "confirmed": False}])
        self.assertEqual((c.status, [m["port"] for m in c.data["missing"]]), (WARN, [9]))
        self.assertIn("not confirmed, absent cables not judged", c.details)

    def test_a_box_of_a_family_with_every_cable_port_down_fails_on_the_ring_ports(self):
        family = [
            {**LAYOUTS[0], "name": "full", "family": {"5": P13}},
            {"name": "bare", "cables": {}, "family": {"5": P13}},
        ]
        up = [(5, 1, 3), (5, 2, 4)]  # only the family ports are up; no cable port is
        c = self.check(up, family)
        self.assertEqual((c.status, c.data["layout"]), (FAIL, "full"))
        self.assertEqual([(m["port"], m["ring"]) for m in c.data["missing"] if m["ring"]][:1], [(9, True)])
        c = self.check([], family)  # no family port up: no floor, so the layout with no cables fits
        self.assertEqual((c.status, c.data["layout"]), (PASS, "bare"))
        # the same box without a family key matches the layout with no cables and passes: the gap the floor closes
        c = self.check(up, [{k: v for k, v in lay.items() if k != "family"} for lay in family])
        self.assertEqual((c.status, c.data["layout"]), (PASS, "bare"))

    def test_a_family_floor_keeps_a_layout_with_more_cables_and_prefers_the_floor_on_a_tie(self):
        fam = [(5, 1, 3), (5, 2, 4)]
        fewer = {"name": "fewer", "cables": {"9": P13}}
        floor = {"name": "floor", "cables": {"9": P13, "13": P13}, "family": {"5": P13}}
        more = {"name": "more", "cables": {"9": P13, "13": P13, "10": P12}}
        c = self.check([k for k in self.ALL if k[0] == 9] + fam, [fewer, floor, more])
        self.assertEqual(c.data["layout"], "floor")  # "fewer" matches exactly but has fewer cables than the floor
        c = self.check([k for k in self.ALL if k[0] != 14] + fam, [fewer, floor, more])
        self.assertEqual(c.data["layout"], "more")  # more cables than the floor still fits
        twin = {"name": "twin", "cables": {"10": P12, "14": P12}}  # as many lanes as the floor
        c = self.check(fam, [twin, floor])
        self.assertEqual(c.data["layout"], "floor")  # a tie goes to the floor, not to the first layout

    def test_a_chip_off_the_bus_does_not_make_its_cable_absent(self):
        d = cable_disc([k for k in self.ALL if k[1:] != (3, 4)])
        d["bdfs"] = {i: b for i, b in d["bdfs"].items() if not b.startswith("0000:8")}  # tray 4 gone
        self.assertEqual(cable_check(d, LAYOUTS).status, PASS)

    def test_lanes_no_layout_expects_are_layout_unknown_with_the_lanes_seen(self):
        c = self.check(self.ALL + [(10, 1, 4)])
        self.assertEqual((c.status, c.data["unknown"]), (WARN, True))
        self.assertIn("layout unknown", c.details)
        self.assertIn("tray 1<->4 port 10", c.details)

    def test_run_links_judges_cables_only_with_layouts(self):
        for layouts, names in ((None, [LINKS_PAIR]), (LAYOUTS, ["links_cables", LINKS_PAIR])):
            phase = Phase(name="links")
            with PairRun():
                run_links(
                    Path("/tt"), phase, Path(tempfile.mkdtemp()), 10, 0, False, lambda: [], False,
                    fake_sys([]), lambda _: cable_disc(self.ALL), cable_layouts=layouts,
                )  # fmt: skip
            self.assertEqual([c.name for c in phase.checks], names)


class LoggedRun(PairRun):
    """A PairRun whose pairs leave the (empty) log a real run leaves."""

    def start(self, d, lab, idx, seconds, tt_metal):
        (d / f"{lab}.log").write_text("")
        return super().start(d, lab, idx, seconds, tt_metal)


ALL_TRACES = tuple((p, p + 1) for p in range(1, 21, 2))
# Rev C: the linking boards' tray pairs (tools/scaleout/node/node.cpp).
LINKING = {1: ((1, 2), (3, 4)), 2: ((1, 2), (3, 4)), 3: ((1, 3), (2, 4))}


def galaxy(trace_pairs=ALL_TRACES, skip=(), cables=(), trays=(1, 2, 3, 4), linking=True) -> dict:
    """Galaxy trays of 8 chips whose built-in links are the TRACE port pairs *trace_pairs* on every tray (but not the
    (tray, first port) of *skip*) and, with *linking*, the linking boards between the trays there, and whose QSFP-DD
    cables are *cables*, a list of (port, tray, tray)."""
    ids = {(t, a): i for i, (t, a) in enumerate((t, a) for t in trays for a in range(1, 9))}
    links: dict = {i: {} for i in ids.values()}

    def join(t1, l1, t2, l2):
        (a1, c1), (a2, c2) = l1, l2
        links[ids[t1, a1]][c1], links[ids[t2, a2]][c2] = [ids[t2, a2], c2], [ids[t1, a1], c1]

    for t in trays:
        for p, q in trace_pairs:
            if (t, p) not in skip:
                for l1, l2 in zip(UBB_ETH_PORTS["TRACE", p], UBB_ETH_PORTS["TRACE", q]):
                    join(t, l1, t, l2)
    for board, tray_pairs in LINKING.items() if linking else ():
        for (a, b), port in ((ab, port) for ab in tray_pairs for port in (1, 2)):
            if a in trays and b in trays and (a, f"LB{board}") not in skip:
                for lane in UBB_ETH_PORTS[f"LINKING_BOARD_{board}", port]:
                    join(a, lane, b, lane)
    for port, a, b in cables:
        for lane in UBB_ETH_PORTS["QSFP_DD", port]:
            join(a, lane, b, lane)
    return {"bdfs": {i: expected_bdf(t, a) for (t, a), i in ids.items()}, "links": links}


class TestLayoutJudgement(unittest.TestCase):
    """What a failed pair is judged as follows the port it is wired to; the layout is read from the trained links."""

    def run_pairs(self, d, rcs=None, **kw):
        phase = Phase(name="links")
        with LoggedRun(rcs) as run:
            failed = pair_test(
                phase, Path(tempfile.mkdtemp()), LINKS_PAIR, 10, d, Path("/tt"), sys_root=fake_sys(list(d["bdfs"].values())), **kw
            )  # fmt: skip
        return phase.checks[0], failed, run

    ALL_FAIL = {f"{t}3:00.0-{t}7:00.0": 1 for t in "0 4 c 8".split()}  # the TRACE P14 pair of each tray

    def test_a_full_layout_tests_every_pair_and_says_which_layout_it_found(self):
        c, failed, run = self.run_pairs(galaxy())
        self.assertEqual((c.status, failed), (PASS, False))
        self.assertIn("layout: trays 1,2,3,4, 104 built-in links", c.data["layout_line"])
        self.assertEqual(len(run.started), c.data["pairs"])
        self.assertEqual(c.data["layout"]["absent"], [])

    def test_a_qsfp_port_without_a_cable_is_named_as_not_cabled(self):
        c, _, _ = self.run_pairs(galaxy(cables=[(9, 1, 3)]))
        self.assertEqual(c.status, PASS)
        self.assertIn("QSFP P1", c.data["layout"]["unused"])
        self.assertNotIn("QSFP P9", c.data["layout"]["unused"])
        self.assertIn("not cabled in this layout (no partner on any tray)", c.data["layout_line"])

    def test_a_built_in_port_down_on_every_tray_is_a_fail(self):
        c, failed, _ = self.run_pairs(galaxy(skip={(t, 13) for t in (1, 2, 3, 4)}))
        self.assertEqual((c.status, failed), (FAIL, True))
        self.assertIn("TRACE P14 U3 ch6,7 down on every tray", c.details)
        self.assertEqual(c.data["layout"]["unused"], [p for p in c.data["layout"]["unused"] if p.startswith("QSFP")])
        three = galaxy(trays=(1, 2, 3), skip={(t, 13) for t in (1, 2, 3)}, linking=False)  # a tray off: not judged
        self.assertEqual(self.run_pairs(three)[0].status, PASS)

    def test_a_pair_one_tray_lacks_and_the_others_have_is_a_fail_naming_that_tray(self):
        c, failed, _ = self.run_pairs(galaxy(skip={(2, 13)}))
        self.assertEqual((c.status, failed), (FAIL, True))
        self.assertIn("TRACE P14 U3 ch6,7 down on tray 2", c.details)
        self.assertEqual({m["trays"][0] for m in c.data["layout"]["absent"]}, {2})

    def test_the_same_pair_failing_on_every_tray_is_one_layout_or_setup_cause_not_four_boards(self):
        c, failed, _ = self.run_pairs(galaxy(), self.ALL_FAIL)
        self.assertEqual((c.status, failed), (FAIL, True))  # a cabled in-box link that fails under load still FAILs
        self.assertIn("fails alike on every tray", c.details)
        self.assertIn("layout or test-setup cause", c.details)
        self.assertNotIn("point at the tray board", c.details)
        self.assertEqual(len(c.data["failed"]), 4)

    def test_a_built_in_pair_failing_on_one_tray_blames_that_trays_board(self):
        c, failed, _ = self.run_pairs(galaxy(), {"43:00.0-47:00.0": 1})
        self.assertEqual((c.status, failed), (FAIL, True))
        self.assertIn("FAIL 43:00.0-47:00.0 (channels 6,7): rc 1", c.details)
        self.assertIn("TRACE P14 - TRACE P13, tray 2: that tray's board", c.details)
        self.assertNotIn("alike", c.details)

    def test_a_qsfp_pair_failing_without_a_descriptor_is_a_warn_saying_so(self):
        c, failed, _ = self.run_pairs(galaxy(cables=[(9, 1, 3)]), {"03:00.0-c3:00.0": 1})
        self.assertEqual((c.status, failed), (WARN, True))
        self.assertIn("WARN 03:00.0-c3:00.0", c.details)
        self.assertIn("no cabling descriptor given", c.details)
        self.assertNotIn("FAIL", c.details)

    def test_a_qsfp_pair_failing_that_the_descriptor_cables_is_a_fail(self):
        for lane in UBB_ETH_PORTS["QSFP_DD", 9]:
            cab = frozenset({frozenset({(1, lane[0], lane[1]), (3, lane[0], lane[1])})})
            c, failed, _ = self.run_pairs(
                galaxy(cables=[(9, 1, 3)]), {"03:00.0-c3:00.0": 1}, cabling=(cab, "cabling descriptor x")
            )
            self.assertEqual(c.status, FAIL if lane[0] == 3 else WARN, lane)

    def test_a_qsfp_link_the_descriptor_cables_that_never_trained_is_a_fail(self):
        a, ch = UBB_ETH_PORTS["QSFP_DD", 9][0]
        cab = frozenset({frozenset({(1, a, ch), (3, a, ch)})})
        c, failed, _ = self.run_pairs(galaxy(), cabling=(cab, "cabling descriptor x"))
        self.assertEqual((c.status, failed), (FAIL, True))
        self.assertIn(
            f"FAIL QSFP-DD link tray 1 U{a} ch{ch} (QSFP P9) not linked, cabled in cabling descriptor x", c.details
        )
        self.assertEqual(len(c.data["cabled_unlinked"]), 2)
        c, failed, _ = self.run_pairs(galaxy(cables=[(9, 1, 3)]), cabling=(cab, "cabling descriptor x"))
        self.assertEqual((c.status, failed), (PASS, False))

    def test_a_qsfp_pair_the_descriptor_does_not_list_is_a_warn_naming_the_descriptor(self):
        c, _, _ = self.run_pairs(
            galaxy(cables=[(9, 1, 3)]), {"03:00.0-c3:00.0": 1}, cabling=(frozenset(), "cabling descriptor x")
        )
        self.assertEqual(c.status, WARN)
        self.assertIn("not cabled in cabling descriptor x", c.details)

    def test_a_pair_with_a_built_in_link_and_a_cable_is_a_fail_even_without_a_descriptor(self):
        d = galaxy(cables=[(9, 1, 3)])
        self.assertEqual(layout(d)["qsfp"], [9])
        c, _, _ = self.run_pairs(d, {"03:00.0-07:00.0": 1})
        self.assertEqual(c.status, FAIL)


FSD = """
hosts { hostname: "other-box" }
hosts { hostname: "box1.example" }
eth_connections {
  connection {
    endpoint_a { host_id: 1 tray_id: 1 asic_location: 3 chan_id: 8 }
    endpoint_b { host_id: 1 tray_id: 3 asic_location: 3 chan_id: 8 }
  }
  connection {
    endpoint_a { host_id: 1 tray_id: 1 asic_location: 3 chan_id: 9 }
    endpoint_b { host_id: 0 tray_id: 1 asic_location: 3 chan_id: 9 }
  }
}
"""


class TestLoadCabling(unittest.TestCase):
    def fsd(self, text=FSD) -> Path:
        d = Path(tempfile.mkdtemp()) / "fsd.textproto"
        d.write_text(text)
        return d

    def test_the_connections_of_this_host_are_the_cabled_links(self):
        cabled, note = load_cabling(self.fsd(), "box1")
        # The one to another host is cabled at this host's end only: the ETH stage judges that end, no pair matches it.
        self.assertEqual(cabled, frozenset({frozenset({(1, 3, 8), (3, 3, 8)}), frozenset({(1, 3, 9)})}))
        self.assertEqual(note, "cabling descriptor fsd.textproto")

    def test_no_descriptor_a_host_it_lacks_or_junk_is_none_given_with_a_note(self):
        self.assertEqual(load_cabling(None), (None, links.NO_DESCRIPTOR))
        self.assertIn("has no host box2", load_cabling(self.fsd(), "box2")[1])
        cabled, note = load_cabling(self.fsd("hosts { hostname: "), "box1")
        self.assertIsNone(cabled)
        self.assertIn("unreadable", note)
        self.assertIsNone(load_cabling(Path("/nonexistent/x.textproto"), "box1")[0])
        two_blocks = FSD + "eth_connections { connection { endpoint_a { host_id: 1 } endpoint_b { host_id: 1 } } }\n"
        self.assertIn("unreadable", load_cabling(self.fsd(two_blocks), "box1")[1])  # not a crash: no pair would run

    def test_run_links_passes_the_descriptor_to_the_pair_test_where_a_listed_cable_fails(self):
        d = galaxy(cables=[(9, 1, 3)])
        f = self.fsd().with_name("fsd2.textproto")
        f.write_text(FSD.replace("box1.example", socket_name()))
        for desc, status in ((None, WARN), (f, FAIL)):
            phase = Phase(name="links")
            with LoggedRun({"03:00.0-c3:00.0": 1}):
                run_links(Path("/tt"), phase, Path(tempfile.mkdtemp()), 10, 0, False, lambda: [], False,
                          fake_sys(list(d["bdfs"].values())), lambda _: d, descriptor=desc)  # fmt: skip
            self.assertEqual(phase.checks[0].status, status, desc)


def socket_name() -> str:
    import socket

    return socket.gethostname().split(".")[0]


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

    def pairs_stopping(self, beat, rcs, err="sfpi not found at /opt/venv/sfpi"):
        """Every pair writes *beat* and a TT_THROW *err* log; *rcs* maps a label to its exit code (default 1)."""
        log = (
            f"2026-12-21 10:06:31.605 | critical |          Always | TT_THROW: {err}\n"
            "Traceback (most recent call last):\nRuntimeError: TT_THROW @ build.cpp:290: tt::exception\n"
        )

        def start(d, lab, idx, seconds, tt_metal):
            (d / f"{lab}.log").write_text(log)
            (d / f"{lab}.beat").write_text(beat)
            return FakeProc(rcs.get(lab, 1))

        phase = Phase(name="links")
        with mock.patch.object(links, "_start_pair", start):
            failed = pair_test(phase, self.out, LINKS_PAIR, 10, disc(), Path("/tt"), sys_root=self.sys)
        return phase.checks[0], failed

    def test_every_pair_stopping_before_its_mesh_opens_is_a_setup_error_with_the_first_error(self):
        c, failed = self.pairs_stopping("open 1797847591", {})
        self.assertFalse(failed)
        self.assertEqual((c.status, c.parts), (SKIP, []))
        self.assertEqual(c.data["setup_error"], "TT_THROW: sfpi not found at /opt/venv/sfpi")
        self.assertNotIn("channels", c.details)

    def test_one_pair_stopping_before_its_mesh_opens_is_still_a_link_fault(self):
        c, failed = self.pairs_stopping("open 1797847591", {"01:00.0-02:00.0": 0, "03:00.0-04:00.0": 0})
        self.assertTrue(failed)
        self.assertEqual(c.status, FAIL)
        self.assertNotIn("setup_error", c.data)

    def test_every_pair_failing_on_a_fabric_error_while_opening_is_a_link_fault(self):
        c, failed = self.pairs_stopping("open 1797847591", {}, err="fabric router sync timeout on chip 0")
        self.assertTrue(failed)
        self.assertEqual(c.status, FAIL)
        self.assertNotIn("setup_error", c.data)

    def test_every_pair_failing_after_its_first_launch_is_a_link_fault(self):
        c, failed = self.pairs_stopping("launch 3", {})
        self.assertTrue(failed)
        self.assertEqual(c.status, FAIL)
        self.assertNotIn("setup_error", c.data)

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
        with mock.patch.object(links, "_sfpi_without_tree", return_value=True):
            call = self.start({"TT_METAL_HOME": str(tree), "TT_METAL_RUNTIME_ROOT": str(tree)}, tree)
        kw, argv = call.kwargs, call.args[0]
        self.assertEqual(list(tree.rglob("router_init.hpp")), [])
        self.assertEqual(kw["cwd"], str(links.GALAXY_DIR))
        self.assertEqual(argv[0], sys.executable)
        self.assertEqual(Path(argv[1]), links.GALAXY_DIR / "fabric_repro.py")
        self.assertNotIn("TT_METAL_HOME", kw["env"])
        self.assertNotIn("TT_METAL_RUNTIME_ROOT", kw["env"])
        self.assertEqual(kw["env"]["TT_VISIBLE_DEVICES"], "3,5")

    def test_a_wheel_without_its_own_sfpi_builds_from_the_tree(self):
        tree = Path(tempfile.mkdtemp())
        with mock.patch.object(links, "_sfpi_without_tree", return_value=False):
            env = self.start({"TT_METAL_HOME": str(tree), "TT_METAL_RUNTIME_ROOT": str(tree)}, tree).kwargs["env"]
        self.assertEqual((env["TT_METAL_HOME"], env["TT_METAL_RUNTIME_ROOT"]), (str(tree), str(tree)))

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

        def links_stage(
            tt_metal, phase, out, pair_s, sweep_s, link_fault, reset, dry_run, max_rounds=None, cable_layouts=None,
            descriptor=None,
        ):  # fmt: skip
            seen.update(
                link_fault=link_fault, pair_s=pair_s, max_rounds=max_rounds, cable_layouts=cable_layouts,
                descriptor=descriptor,
            )  # fmt: skip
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
        from diag.galaxy import expected_bdf
        from diag_runner import overall_status

        def report(*checks):
            return {"phases": {"busbar": {"status": "SKIP", "gates": True, "checks": [asdict(c) for c in checks]}}}

        self.assertEqual(overall_status(report(setup_error("busbar_burst1", "didt could not run"))), "WARN")
        self.assertEqual(overall_status(report()), "WARN")  # nothing ran and no HSC was read: not a PASS
        power = Check(name="tray_power", status="PASS", details="all trays")
        self.assertEqual(overall_status(report(power, Check(name="busbar_burst1", status="PASS", details=""))), "PASS")
        dropped = Check(
            name="pcie_enum", status="FAIL", details="tray 2 gone", parts=[expected_bdf(2, a) for a in range(1, 9)]
        )
        self.assertEqual(overall_status(report(power, dropped)), "FAIL")
        self.assertEqual(overall_status(report(power, dropped), known_dropped=[2]), "PASS")

    def test_a_failed_bus_bar_link_check_arms_the_sweep(self):
        for name, fault in (("busbar_link_fault", True), ("busbar_hang", True), ("busbar_uv", False)):
            seen = self.run_with([Check(name=name, status=FAIL, details="x", ip="eth")])
            self.assertEqual((seen["link_fault"], seen["pair_s"]), (fault, 3), name)
        self.assertFalse(self.run_with([])["link_fault"])

    def test_a_smoke_run_limits_the_pair_test_to_its_first_round(self):
        self.assertIsNone(self.run_with([])["max_rounds"])
        self.assertEqual(self.run_with([], cfg='{"pair_s": 3, "smoke": true}')["max_rounds"], 1)

    def test_cable_layouts_reach_the_links_stage_and_are_checked(self):
        self.assertIsNone(self.run_with([])["cable_layouts"])
        layouts = [{**LAYOUTS[0], "family": {"5": P13}}, LAYOUTS[1]]
        cfg = json.dumps({"pair_s": 3, "cable_layouts": layouts})
        self.assertEqual(self.run_with([], cfg=cfg)["cable_layouts"], layouts)
        for bad in (
            {"name": "x", "cables": {"9": [[1, 5]]}},
            {"name": "x", "cables": {"3": [[1, 2]]}},
            {"cables": {}},
            {"name": "x", "cables": {}, "ring": ["9"]},
            {"name": "x", "cables": {}, "confirmed": "no"},
            {"name": "x", "cables": {}, "family": {"9": [[1, 2]]}},
            {"name": "x", "cables": {}, "family": {"5": [[1, 5]]}},
            {"name": "x", "cables": {}, "family": [[1, 2]]},
        ):
            with self.assertRaises(ValueError):
                stage_config(json.dumps({"cable_layouts": [bad]}))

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
