#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""scripts/tt-device-lock.sh and tt-probe.sh's resets, without devices: a stub tt-smi and a fake tt_umd.

The script runs from a copy whose /tmp/tt-device* and /dev/tenstorrent paths point into a temp dir, so no real lock
or device is touched. The fake tt_umd reports the links and the UMD-to-PCI order each test gives it, so the cases
cover cablings and chip orders other than the box the change was tested on.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]

FAKE_UMD = """
import json, os

class _Descriptor:
    def __init__(self, d):
        self.d = d
    def get_ethernet_connections(self):
        return {int(c): {int(ch): tuple(peer) for ch, peer in chans.items()} for c, chans in self.d["links"].items()}
    def get_chips_with_mmio(self):
        return {int(c): pci for c, pci in self.d["mmio"].items()}

class TopologyDiscovery:
    @staticmethod
    def create_cluster_descriptor():
        with open(os.environ["FAKE_UMD_CALLS"], "a") as f:
            f.write("discover TT_VISIBLE_DEVICES=%s\\n" % os.environ.get("TT_VISIBLE_DEVICES", "unset"))
        d = json.load(open(os.environ["FAKE_UMD"]))
        if d.get("fail"):
            raise RuntimeError("discovery failed")
        return _Descriptor(d)
"""


def topology(edges, pci_order, fail=False):
    """UMD's view: `edges` are (chip, chip) Ethernet links; UMD chip i is PCI device pci_order[i]."""
    links, channel = {}, {}
    for a, b in edges:
        for x, y in ((a, b), (b, a)):
            ch = channel[x] = channel.get(x, -1) + 1
            links.setdefault(str(x), {})[str(ch)] = [y, 0]
    return {"links": links, "mmio": {str(c): p for c, p in enumerate(pci_order)}, "fail": fail}


# The Blackhole LoudBox the change was tested on: a 2x4 ladder, UMD 0..7 = PCI 2,3,1,0,6,7,5,4.
LADDER = [(0, 1), (1, 2), (2, 3), (3, 0), (2, 5), (3, 4), (4, 5), (5, 6), (6, 7), (7, 4)]
LADDER_PCI = [2, 3, 1, 0, 6, 7, 5, 4]
# Other cablings and chip orders.
TWO_SQUARES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]  # two 2x2 boxes, no link between
LINE = [(0, 3), (3, 1), (1, 6), (6, 2), (2, 7), (7, 4), (4, 5)]  # one 1x8 line, chips cabled out of id order
OTHER_PCI = [7, 0, 5, 2, 6, 1, 4, 3]


class TtDeviceResetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.dev = self.base / "dev"
        self.dev.mkdir()
        (self.base / "locks").mkdir()
        (self.base / "links").mkdir()  # /var/tmp
        (self.base / "scripts").mkdir()
        for name in ("tt-device-lock.sh", "tt-probe.sh"):
            text = (SCRIPTS / name).read_text()
            text = text.replace("/var/tmp/tt-device", f"{self.base}/links/tt-device")
            text = text.replace("/tmp/tt-device", f"{self.base}/locks/tt-device")
            (self.base / "scripts" / name).write_text(text.replace("/dev/tenstorrent", str(self.dev)))
        self.lock_sh = self.base / "scripts/tt-device-lock.sh"
        self.assertIn(f"{self.base}/locks/tt-device.lock", self.lock_sh.read_text())
        self.left = []
        bin_dir, umd_dir = self.base / "bin", self.base / "umd"
        bin_dir.mkdir()
        umd_dir.mkdir()
        (umd_dir / "tt_umd.py").write_text(FAKE_UMD)
        self.events = self.base / "events"
        tt_smi = bin_dir / "tt-smi"
        tt_smi.write_text(
            f'#!/bin/bash\necho "tt-smi $* TT_VISIBLE_DEVICES=${{TT_VISIBLE_DEVICES-unset}}" >> {self.events}\n'
            "sleep 0.2\nexit ${FAKE_TT_SMI_RC:-0}\n"
        )
        tt_smi.chmod(0o755)
        self.env = dict(
            os.environ,
            PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            PYTHONPATH=str(umd_dir),
            FAKE_UMD=str(self.base / "umd.json"),
            FAKE_UMD_CALLS=str(self.base / "umd_calls"),
        )
        for name in (
            "TT_VISIBLE_DEVICES",
            "TT_DEVICE_RESET_TIMEOUT",
            "TT_DEVICE_LINKED_CHIPS",
            "TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS",
            "TT_METAL_SIMULATOR",
            "TT_DEVICE_TIMING_LOG",
        ):
            self.env.pop(name, None)

    def host(self, edges, pci_order, fail=False):
        for pci in pci_order:
            (self.dev / str(pci)).touch()
        (self.base / "umd.json").write_text(json.dumps(topology(edges, pci_order, fail)))

    def run_lock(self, visible, then="", hold_s=0, reset=True, before=""):
        """Takes the lock as run_safe_pytest.sh does, holds it `hold_s` seconds, runs `before`, calls tt_device_reset,
        runs `then`."""
        visible_line = f"export TT_VISIBLE_DEVICES={visible}" if visible is not None else ""
        script = textwrap.dedent(
            f"""\
            {visible_line}
            . {self.lock_sh}
            tt_device_lock_setup && tt_device_lock_open && flock "$TT_DEVICE_LOCK_MODE" 9 && tt_device_lock_chips || exit 9
            sleep {hold_s}
            {before}
            {"tt_device_reset 2>> " + str(self.base) + "/stderr; echo rc=$?" if reset else ""}
            {then}
            """
        )
        return subprocess.Popen(["bash", "-c", script], env=self.env, stdout=subprocess.PIPE, text=True)

    def reset(self, visible, then="", before=""):
        proc = self.run_lock(visible, then, before=before)
        out, _ = proc.communicate(timeout=30)
        return out

    def resets(self):
        return [line for line in self.read(self.events) if line.startswith("tt-smi")]

    def read(self, path):
        return path.read_text().splitlines() if path.exists() else []

    # --- which boards are reset, from what UMD reports ---

    def test_ring_linked_to_the_rest_resets_every_board(self):
        self.host(LADDER, LADDER_PCI)
        for visible in ("0,1,2,3", "2,3,4,5", "4,5,6,7", "6"):
            self.events.unlink(missing_ok=True)
            self.assertIn("rc=0", self.reset(visible))
            self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"], visible)

    def test_isolated_set_resets_only_its_own_boards_by_umd_id(self):
        self.host(TWO_SQUARES, OTHER_PCI)
        self.assertIn("rc=0", self.reset("7,6,5,4"))
        # UMD ids, as TT_VISIBLE_DEVICES names them, not the PCI numbers 6,4,1,3 of those chips.
        self.assertEqual(self.resets(), ["tt-smi -r 4 5 6 7 TT_VISIBLE_DEVICES=unset"])
        self.events.unlink()
        self.reset("2,3,4,5")  # spans both boxes, linked to 0,1 and 6,7
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])

    def test_other_cabling_follows_the_links_not_the_chip_ids(self):
        self.host(LINE, OTHER_PCI)
        self.reset("0,3,1,6,2,7,4")  # 7 of the 8 chips: 4 is linked to 5
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])
        self.events.unlink()
        self.host([(0, 3), (3, 1), (5, 4)], OTHER_PCI)  # 0,1,3 linked only to each other
        self.reset("1,0,3")
        self.assertEqual(self.resets(), ["tt-smi -r 0 1 3 TT_VISIBLE_DEVICES=unset"])

    def test_no_links_resets_only_its_own_board(self):
        self.host([], OTHER_PCI)
        self.reset("3")
        self.assertEqual(self.resets(), ["tt-smi -r 3 TT_VISIBLE_DEVICES=unset"])

    def test_links_that_cannot_be_read_reset_every_board(self):
        self.host(TWO_SQUARES, OTHER_PCI, fail=True)
        self.reset("4,5,6,7")
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])
        self.assertEqual(self.read(self.base / "umd_calls"), ["discover TT_VISIBLE_DEVICES=unset"])

    def test_every_chip_or_no_visible_devices_is_unchanged(self):
        self.host(LADDER, LADDER_PCI)
        self.reset("0,1,2,3,4,5,6,7")
        self.reset(None)
        self.assertEqual(
            self.resets(), ["tt-smi -r 0 1 2 3 4 5 6 7 TT_VISIBLE_DEVICES=unset", "tt-smi -r TT_VISIBLE_DEVICES=unset"]
        )
        self.assertEqual(self.read(self.base / "umd_calls"), [])  # no discovery, no wait for the host lock

    def test_tt_smi_exit_code_is_returned(self):
        self.host(LADDER, LADDER_PCI)
        self.env["FAKE_TT_SMI_RC"] = "127"
        self.assertIn("rc=127", self.reset("0,1,2,3"))

    # --- the lock around a whole-box reset ---

    def test_whole_box_reset_waits_for_runs_on_other_chips(self):
        self.host(LADDER, LADDER_PCI)
        other = self.run_lock("4,5,6,7", then=f"echo other-done >> {self.events}", hold_s=1.5, reset=False)
        time.sleep(0.5)
        self.reset("0,1,2,3")
        other.communicate(timeout=30)
        self.assertEqual(self.read(self.events), ["other-done", "tt-smi -r TT_VISIBLE_DEVICES=unset"])

    def test_chips_are_locked_again_after_the_reset(self):
        self.host(LADDER, LADDER_PCI)
        chip0 = f"{self.base}/locks/tt-device.lock.chip0"
        out = self.reset("0,1,2,3", then=f"flock -n {chip0} true && echo chip0-free || echo chip0-held")
        self.assertIn("chip0-held", out)

    def test_two_runs_that_reset_together_do_not_deadlock(self):
        self.host(LADDER, LADDER_PCI)
        runs = [self.run_lock(v, hold_s=0.5) for v in ("0,1,2,3", "4,5,6,7")]
        outs = [run.communicate(timeout=30)[0] for run in runs]
        self.assertEqual(outs, ["rc=0\n", "rc=0\n"])
        self.assertEqual(len(self.resets()), 1)  # of every board: the second run finds its chips reset
        self.assertIn("not resetting them again", (self.base / "stderr").read_text())

    def test_run_waiting_for_its_chips_does_not_deadlock_a_reset(self):
        # The waiter holds the host lock shared while it waits for chips 2,3, which the resetting run holds.
        self.host(LADDER, LADDER_PCI)
        resetting = self.run_lock("0,1,2,3", hold_s=1)
        time.sleep(0.3)
        waiter = self.run_lock("2,3,4,5")
        self.assertEqual(resetting.communicate(timeout=30)[0], "rc=0\n")
        self.assertEqual(waiter.communicate(timeout=30)[0], "rc=0\n")

    def test_reset_gives_up_after_the_timeout(self):
        self.host(LADDER, LADDER_PCI)
        self.env["TT_DEVICE_RESET_TIMEOUT"] = "1"
        other = self.run_lock("4,5,6,7", hold_s=4, reset=False)
        time.sleep(0.5)
        self.assertIn("rc=1", self.reset("0,1,2,3"))
        self.assertEqual(self.resets(), [])
        self.assertIn("still waiting", (self.base / "stderr").read_text())
        self.assertIn("not resetting", (self.base / "stderr").read_text())
        self.assertTrue(self.flag("0-1-2-3").exists())
        other.communicate(timeout=30)

    def test_no_reset_without_the_host_lock(self):
        self.host(LADDER, LADDER_PCI)
        started = time.monotonic()
        self.assertIn("rc=1", self.reset("0,1,2,3", before="exec 9<&-"))  # flock fails: fd 9 is closed
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(self.resets(), [])

    # --- dirty chips: seen by every run that uses one of them ---

    IS_DIRTY = '[[ -f "$TT_DEVICE_DIRTY_FLAG" ]] && echo dirty || echo clean'

    def flag(self, key=""):
        return self.base / "locks" / ("tt-device.dirty" + (f".{key}" if key else ""))

    def leave_dirty(self, *keys):
        self.left = [self.flag(key) for key in keys]
        for flag in self.left:
            flag.touch()

    def starts(self, visible):
        """What a run on `visible` finds once it has its locks: "dirty" (it resets first) or "clean"."""
        found = self.run_lock(visible, then=self.IS_DIRTY, reset=False).communicate(timeout=30)[0].strip()
        for flag in (self.base / "locks").glob("tt-device.dirty*"):
            if flag not in self.left:
                flag.unlink()
        return found

    def test_run_that_gets_the_chips_before_the_reset_sees_they_are_dirty(self):
        # 6,7 keeps the reset of 0-3 waiting; 2,3,4,5 gets the released chips first.
        self.host(TWO_SQUARES, OTHER_PCI)
        other = self.run_lock("6,7", hold_s=2.5, reset=False)
        time.sleep(0.3)
        resetting = self.run_lock("0,1,2,3", hold_s=0.5)
        time.sleep(0.2)
        waiter = self.run_lock("2,3,4,5", then=self.IS_DIRTY, reset=False)
        self.assertEqual(waiter.communicate(timeout=30)[0], "dirty\n")
        self.assertEqual(self.resets(), [])  # it started before the reset
        self.assertEqual(resetting.communicate(timeout=30)[0], "rc=0\n")
        other.communicate(timeout=30)

    def test_a_dirty_flag_counts_for_every_run_on_its_chips(self):
        self.host(LADDER, LADDER_PCI)
        self.leave_dirty("0-1-2-3")
        for visible, found in (("0,1,2,3", "dirty"), ("3,4", "dirty"), ("4,5,6,7", "clean"), (None, "dirty")):
            self.assertEqual(self.starts(visible), found, visible)
        self.flag("0-1-2-3").unlink()
        self.leave_dirty("")  # a whole-host run
        self.assertEqual(self.starts("6"), "dirty")

    def test_chip_10_is_not_chip_1(self):
        self.host(LADDER, LADDER_PCI)
        self.leave_dirty("10-11")
        self.assertEqual(self.starts("0,1"), "clean")

    def test_a_reset_of_every_board_voids_older_flags(self):
        self.host(LADDER, LADDER_PCI)
        self.leave_dirty("4-5", "6-7", "")
        self.assertEqual(self.starts("7"), "dirty")
        self.assertIn("rc=0", self.reset("0,1,2,3", then='rm -f "$TT_DEVICE_DIRTY_FLAG"'))
        self.assertEqual(self.starts("5,6"), "clean")
        self.assertEqual(self.starts("7"), "clean")
        self.flag("6-7").touch()  # dirty again, after the reset
        self.assertEqual(self.starts("7"), "dirty")

    def test_a_reset_of_some_boards_voids_flags_only_for_them(self):
        self.host(TWO_SQUARES, OTHER_PCI)
        self.leave_dirty("")
        self.assertIn("rc=0", self.reset("0,1,2,3", then='rm -f "$TT_DEVICE_DIRTY_FLAG"'))
        self.assertEqual(self.starts("0,1"), "clean")
        self.assertEqual(self.starts("4,5,6,7"), "dirty")

    def test_a_failed_reset_voids_nothing(self):
        self.host(LADDER, LADDER_PCI)
        self.env["FAKE_TT_SMI_RC"] = "1"
        self.leave_dirty("0-1-2-3")
        self.assertIn("rc=1", self.reset("0,1,2,3"))
        self.assertEqual(self.starts("2,3"), "dirty")

    def test_overlapping_runs_share_one_reset(self):
        self.host(LADDER, LADDER_PCI)
        first = self.run_lock("0,1,2,3", hold_s=0.8)
        time.sleep(0.3)
        chip2 = f"{self.base}/locks/tt-device.lock.chip2"
        held = f"flock -n {chip2} true && echo free || echo held"
        second = self.run_lock("2,3,4,5", then=held)
        self.assertEqual(first.communicate(timeout=30)[0], "rc=0\n")
        self.assertEqual(second.communicate(timeout=30)[0], "rc=0\nheld\n")
        self.assertEqual(len(self.resets()), 1)

    def test_a_reset_of_other_boards_does_not_replace_this_one(self):
        self.host(TWO_SQUARES, OTHER_PCI)
        runs = [self.run_lock(v, hold_s=0.5) for v in ("0,1,2,3", "4,5,6,7")]
        for run in runs:
            self.assertEqual(run.communicate(timeout=30)[0], "rc=0\n")
        self.assertEqual(
            sorted(self.resets()),
            ["tt-smi -r 0 1 2 3 TT_VISIBLE_DEVICES=unset", "tt-smi -r 4 5 6 7 TT_VISIBLE_DEVICES=unset"],
        )

    def test_a_run_that_cannot_mark_its_chips_resets_anyway(self):
        self.host(LADDER, LADDER_PCI)
        self.assertIn("rc=0", self.reset("4,5,6,7", then='rm -f "$TT_DEVICE_DIRTY_FLAG"'))  # leaves a reset stamp
        no_flag = f"TT_DEVICE_DIRTY_FLAG={self.base}/missing/flag"
        self.assertIn("rc=0", self.reset("0,1,2,3", before=no_flag))
        self.assertEqual(len(self.resets()), 2)

    def theirs(self, *keys):
        """Makes the flags of `keys` another user's, for the script: it asks _tt_device_is_mine."""
        self.leave_dirty(*keys)
        names = "|".join(str(flag) for flag in self.left)
        with self.lock_sh.open("a") as f:
            f.write(f'\n_tt_device_is_mine() {{ case "$1" in {names}) return 1 ;; esac; }}\n')

    def test_another_users_flag_causes_one_reset(self):
        self.host(LADDER, LADDER_PCI)
        self.theirs("0-1-2-3", "")
        for visible in ("0,1,2,3", None):
            self.assertEqual(self.starts(visible), "dirty", visible)
        # The reset leaves their flags in place, as a sticky /tmp does.
        self.assertIn("rc=0", self.reset("0,1,2,3", then='rm -f "$TT_DEVICE_DIRTY_FLAG"'))
        self.assertTrue(self.flag("0-1-2-3").exists())
        for visible in ("0,1,2,3", "2,3", None):
            self.assertEqual(self.starts(visible), "clean", visible)

    def test_a_killed_run_is_seen_next_to_another_users_flag(self):
        self.host(LADDER, LADDER_PCI)
        self.theirs("0-1-2-3", "")
        mine = {"0,1,2,3": self.flag(f"0-1-2-3.u{os.getuid()}"), None: self.flag(f"u{os.getuid()}")}
        for visible, flag in mine.items():
            self.assertIn("rc=0", self.reset(None, then='rm -f "$TT_DEVICE_DIRTY_FLAG"'))
            # As run_safe_pytest.sh: marked for the run, not cleared when it is killed.
            self.run_lock(visible, then='touch "$TT_DEVICE_DIRTY_FLAG"', reset=False).communicate(timeout=30)
            self.assertTrue(flag.exists(), flag)
            self.left.append(flag)
            for other in ("0,1,2,3", "3,4", None):
                self.assertEqual(self.starts(other), "dirty", (visible, other))
            self.assertEqual(self.starts("4,5"), "clean" if visible else "dirty")

    def test_flag_another_user_makes_during_the_wait_is_not_used(self):
        self.host(LADDER, LADDER_PCI)
        self.theirs("0-1-2-3")
        self.flag("0-1-2-3").unlink()  # not there yet
        holder = self.run_lock("0,1,2,3", hold_s=1, reset=False)
        time.sleep(0.3)
        waiter = self.run_lock("0,1,2,3", then='echo "$TT_DEVICE_DIRTY_FLAG"', reset=False)
        time.sleep(0.3)
        self.flag("0-1-2-3").touch()
        holder.communicate(timeout=30)
        self.assertEqual(waiter.communicate(timeout=30)[0], f"{self.flag('0-1-2-3')}.u{os.getuid()}\n")

    def test_own_flag_older_than_a_reset_is_removed(self):
        self.host(LADDER, LADDER_PCI)
        self.leave_dirty("4-5")
        self.assertIn("rc=0", self.reset("0,1,2,3", then='rm -f "$TT_DEVICE_DIRTY_FLAG"'))
        self.assertEqual(self.starts("4,5"), "clean")
        self.assertFalse(self.flag("4-5").exists())

    # --- TT_DEVICE_LINKED_CHIPS: only this run's boards, while runs on chips not linked to them go on ---

    CLEAR = 'rm -f "$TT_DEVICE_DIRTY_FLAG"'

    def own_scope(self, linked="none"):
        self.env["TT_DEVICE_LINKED_CHIPS"] = linked

    def test_own_scope_resets_only_its_boards_while_unlinked_runs_go_on(self):
        self.host(TWO_SQUARES, OTHER_PCI)
        self.own_scope()
        other = self.run_lock("4,5,6,7", then=f"echo other-done >> {self.events}", hold_s=2, reset=False)
        time.sleep(0.5)
        self.assertIn("rc=0", self.reset("0,1,2,3", then=self.CLEAR))
        other.communicate(timeout=30)
        self.assertEqual(self.read(self.events), ["tt-smi -r 0 1 2 3 TT_VISIBLE_DEVICES=unset", "other-done"])
        self.assertEqual(self.read(self.base / "umd_calls"), [])  # no discovery next to a running test

    def test_own_scope_waits_for_a_run_on_linked_chips_and_keeps_new_ones_off(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("4,5")
        first = self.run_lock("4,5,6,7", then=f"echo first-done >> {self.events}", hold_s=1.5, reset=False)
        time.sleep(0.5)
        resetting = self.run_lock("0,1,2,3")
        time.sleep(0.3)
        after = self.run_lock("4,5,6,7", then=f"echo after-runs >> {self.events}", reset=False)
        for run in (first, resetting, after):
            run.communicate(timeout=30)
        got = self.read(self.events)
        self.assertEqual(sorted(got), ["after-runs", "first-done", "tt-smi -r 0 1 2 3 TT_VISIBLE_DEVICES=unset"])
        self.assertEqual(got[0], "first-done")

    def test_linked_chips_are_free_again_after_the_reset(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("4,5")
        lock = f"{self.base}/locks/tt-device.lock.chip"
        show = f"for c in 0 3 4 5; do flock -n {lock}$c true && echo $c-free || echo $c-held; done"
        self.assertEqual(self.reset("0,1,2,3", then=show).split(), ["rc=0", "0-held", "3-held", "4-free", "5-free"])

    def test_linked_runs_that_reset_together_do_not_deadlock(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("4,5")
        first = self.run_lock("0,1,2,3", hold_s=0.5)
        self.own_scope("2,3")
        second = self.run_lock("4,5,6,7", hold_s=0.5)
        self.assertEqual([r.communicate(timeout=30)[0] for r in (first, second)], ["rc=0\n", "rc=0\n"])
        self.assertEqual(len(self.resets()), 2)

    def test_own_scope_gives_up_on_a_long_linked_run(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("4,5")
        self.env["TT_DEVICE_RESET_TIMEOUT"] = "1"
        other = self.run_lock("4,5,6,7", hold_s=3, reset=False)
        time.sleep(0.5)
        self.assertIn("rc=1", self.reset("0,1,2,3"))
        self.assertEqual(self.resets(), [])
        self.assertTrue(self.flag("0-1-2-3").exists())
        other.communicate(timeout=30)

    def test_own_scope_resets_when_the_chips_could_not_be_marked(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("4,5")
        no_flag = f"TT_DEVICE_DIRTY_FLAG={self.base}/missing/flag"
        self.assertIn("rc=0", self.reset("0,1,2,3", before=no_flag))
        self.assertEqual(len(self.resets()), 1)

    def test_a_linked_list_that_names_an_own_chip_does_not_unlock_it(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("3,4,5")
        chip3 = f"{self.base}/locks/tt-device.lock.chip3"
        self.assertIn("held", self.reset("0,1,2,3", then=f"flock -n {chip3} true && echo free || echo held"))

    def test_after_an_own_scope_reset_only_runs_across_its_edge_are_dirty(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope()
        self.reset("0,1,2,3", then=self.CLEAR)
        for visible, found in (
            ("0,1,2,3", "clean"),
            ("4,5,6,7", "clean"),
            ("0,1", "clean"),
            ("2,3,4,5", "dirty"),
            (None, "dirty"),
            ("0,1,2,3,4,5,6,7", "dirty"),
        ):
            self.assertEqual(self.starts(visible), found, visible)

    def test_a_run_across_the_edge_resets_every_board_whatever_its_scope(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope()
        self.reset("0,1,2,3", then=self.CLEAR)
        self.events.unlink()
        self.assertIn("rc=0", self.reset("2,3,4,5", then=self.CLEAR))
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])
        for visible in ("2,3,4,5", None):  # every link is up again
            self.assertEqual(self.starts(visible), "clean", visible)

    def test_down_links_are_not_mistaken_for_no_links(self):
        self.host(TWO_SQUARES, OTHER_PCI)  # what UMD reports while the links between the squares are down
        self.own_scope()
        self.reset("0,1", then=self.CLEAR)
        self.events.unlink()
        del self.env["TT_DEVICE_LINKED_CHIPS"]
        self.assertIn("rc=0", self.reset("0,1,2,3", then=self.CLEAR))
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])

    def test_own_scope_resets_run_one_at_a_time(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope()
        tt_smi = self.base / "bin/tt-smi"
        tt_smi.write_text(f"#!/bin/bash\necho start >> {self.events}\nsleep 0.4\necho end >> {self.events}\n")
        runs = [self.run_lock(v, hold_s=0.3) for v in ("0,1,2,3", "4,5,6,7")]
        for run in runs:
            self.assertEqual(run.communicate(timeout=30)[0], "rc=0\n")
        self.assertEqual(self.read(self.events), ["start", "end", "start", "end"])

    def restore(self, *args):
        script = f'. {self.lock_sh}; tt_device_restore_links {" ".join(args)}; echo rc=$?'
        env = dict(self.env, TT_VISIBLE_DEVICES="0,1,2,3")  # as run_eval's own environment: not used
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=30).stdout

    def test_links_are_restored_once_nobody_is_on_the_host(self):
        self.host(LADDER, LADDER_PCI)
        self.assertIn("rc=0", self.restore())
        self.assertEqual(self.resets(), [])  # no link is down
        self.own_scope("4,5")
        self.reset("0,1,2,3", then=self.CLEAR)
        self.events.unlink()
        other = self.run_lock("4,5,6,7", hold_s=1.5, reset=False)
        time.sleep(0.5)
        self.assertIn("rc=1", self.restore("0"))
        self.assertEqual(self.resets(), [])
        self.assertIn("rc=0", self.restore("20"))
        other.communicate(timeout=30)
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])
        self.assertIn("rc=0", self.restore())  # nothing left to do
        self.assertEqual(len(self.resets()), 1)
        self.assertEqual(self.starts(None), "clean")

    def test_links_can_be_restored_without_a_flag(self):
        self.host(LADDER, LADDER_PCI)
        self.assertIn("rc=0", self.restore("0", "always"))
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])

    def test_the_links_flag_outlives_a_cleared_tmp(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope("4,5")
        self.reset("0,1,2,3", then=self.CLEAR)
        for path in (self.base / "locks").iterdir():  # Slurm's epilog, when the job ends
            path.unlink()
        self.assertEqual(self.starts("2,3,4,5"), "dirty")
        self.assertEqual(self.starts("0,1,2,3"), "clean")

    def test_a_links_flag_from_before_the_boot_does_not_count(self):
        self.host(LADDER, LADDER_PCI)
        flag = self.base / "links/tt-device.links-down.0-1-2-3"
        flag.touch()
        self.assertEqual(self.starts(None), "dirty")
        os.utime(flag, (1, 1))
        self.assertEqual(self.starts(None), "clean")

    def test_a_failed_own_scope_reset_leaves_the_chips_dirty(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope()
        self.env["FAKE_TT_SMI_RC"] = "1"
        self.assertIn("rc=1", self.reset("0,1,2,3"))
        self.assertEqual(self.starts("0,1,2,3"), "dirty")
        self.assertEqual(self.starts("4,5,6,7"), "clean")

    def test_scope_needs_visible_devices(self):
        self.host(LADDER, LADDER_PCI)
        self.own_scope()
        self.reset(None)
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])

    # --- one Inspector port per run ---

    def inspector(self, visible):
        show = 'echo "${TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS-unset}"'
        return self.run_lock(visible, then=show, reset=False).communicate(timeout=30)[0].strip()

    def test_runs_on_other_chips_get_other_inspector_ports(self):
        self.host(LADDER, LADDER_PCI)
        self.assertEqual(self.inspector("3,2,1,0"), "localhost:50100")
        self.assertEqual(self.inspector("4,5,6,7"), "localhost:50164")
        self.assertEqual(self.inspector(None), "unset")
        self.env["TT_METAL_INSPECTOR_RPC_SERVER_ADDRESS"] = "127.0.0.1:6000"
        self.assertEqual(self.inspector("4,5,6,7"), "127.0.0.1:6000")

    # --- the python that reads the links ---

    def test_links_are_read_with_the_python_env_of_the_checkout(self):
        self.host(TWO_SQUARES, OTHER_PCI)
        (self.base / "umd/tt_umd.py").rename(self.base / "tt_umd.py")
        (self.base / "umd/tt_umd.py").write_text("raise ImportError('no tt_umd in the system python3')\n")
        self.reset("4,5,6,7")
        self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"])
        self.assertIn("could not read the chip links", (self.base / "stderr").read_text())
        self.events.unlink()
        python = self.base / "python_env/bin/python3"
        python.parent.mkdir(parents=True)
        python.write_text(f'#!/bin/bash\nPYTHONPATH={self.base} exec {sys.executable} "$@"\n')
        python.chmod(0o755)
        self.reset("4,5,6,7")
        self.assertEqual(self.resets(), ["tt-smi -r 4 5 6 7 TT_VISIBLE_DEVICES=unset"])

    # --- tt-probe.sh ---

    def probe(self, code):
        return subprocess.run(
            ["bash", str(self.base / "scripts/tt-probe.sh"), "op"],
            input=code,
            env=dict(self.env, TT_VISIBLE_DEVICES="0,1,2,3"),
            capture_output=True,
            text=True,
        )

    def test_probe_that_passes_does_not_reset(self):
        self.host(LADDER, LADDER_PCI)
        self.assertEqual(self.probe("print('ok')").returncode, 0)
        self.assertEqual(self.resets(), [])
        self.assertFalse(self.flag("0-1-2-3").exists())

    def test_probe_that_may_leave_the_device_dirty_resets(self):
        self.host(LADDER, LADDER_PCI)
        hang = "import os; os.system(os.environ['TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE'])"
        stuck = "print('Skipping RISC reset on device 0 during teardown')"
        for code, rc in (("raise SystemExit(5)", 1), (hang, 2), (stuck, 0)):
            self.events.unlink(missing_ok=True)
            self.assertEqual(self.probe(code).returncode, rc, code)
            self.assertEqual(self.resets(), ["tt-smi -r TT_VISIBLE_DEVICES=unset"], code)
            self.assertFalse(self.flag("0-1-2-3").exists())

    def test_killed_probe_leaves_the_chips_dirty(self):
        self.host(LADDER, LADDER_PCI)
        self.probe("import os, signal; os.kill(os.getppid(), signal.SIGKILL)")
        self.assertEqual(self.resets(), [])
        self.assertTrue(self.flag("0-1-2-3").exists())


if __name__ == "__main__":
    unittest.main()
