#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt_device_reset in scripts/tt-device-lock.sh, without devices: a stub tt-smi and a fake tt_umd.

The script runs from a copy whose /tmp/tt-device* and /dev/tenstorrent paths point into a temp dir, so no real lock
or device is touched. The fake tt_umd reports the links and the UMD-to-PCI order each test gives it, so the cases
cover cablings and chip orders other than the box the change was tested on.
"""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import textwrap
import time
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tt-device-lock.sh"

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
        text = SCRIPT.read_text()
        self.assertIn("/tmp/tt-device", text)
        text = text.replace("/tmp/tt-device", f"{self.base}/locks/tt-device").replace("/dev/tenstorrent", str(self.dev))
        self.lock_sh = self.base / "tt-device-lock.sh"
        self.lock_sh.write_text(text)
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
        self.env.pop("TT_VISIBLE_DEVICES", None)

    def host(self, edges, pci_order, fail=False):
        for pci in pci_order:
            (self.dev / str(pci)).touch()
        (self.base / "umd.json").write_text(json.dumps(topology(edges, pci_order, fail)))

    def run_lock(self, visible, then="", hold_s=0, reset=True):
        """Takes the lock as run_safe_pytest.sh does, holds it `hold_s` seconds, calls tt_device_reset, runs `then`."""
        visible_line = f"export TT_VISIBLE_DEVICES={visible}" if visible is not None else ""
        script = textwrap.dedent(
            f"""\
            {visible_line}
            . {self.lock_sh}
            tt_device_lock_setup && tt_device_lock_open && flock "$TT_DEVICE_LOCK_MODE" 9 && tt_device_lock_chips || exit 9
            sleep {hold_s}
            {"tt_device_reset 2>> " + str(self.base) + "/stderr; echo rc=$?" if reset else ""}
            {then}
            """
        )
        return subprocess.Popen(["bash", "-c", script], env=self.env, stdout=subprocess.PIPE, text=True)

    def reset(self, visible, then=""):
        proc = self.run_lock(visible, then)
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
        self.assertEqual(len(self.resets()), 2)

    def test_run_waiting_for_its_chips_does_not_deadlock_a_reset(self):
        # The waiter holds the host lock shared while it waits for chips 2,3, which the resetting run holds.
        self.host(LADDER, LADDER_PCI)
        resetting = self.run_lock("0,1,2,3", hold_s=1)
        time.sleep(0.3)
        waiter = self.run_lock("2,3,4,5")
        self.assertEqual(resetting.communicate(timeout=30)[0], "rc=0\n")
        self.assertEqual(waiter.communicate(timeout=30)[0], "rc=0\n")


if __name__ == "__main__":
    unittest.main()
