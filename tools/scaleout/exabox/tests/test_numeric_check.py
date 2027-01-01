#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""numeric_check.py's chip naming without a device: a metal id -> PCI address from UMD's cluster descriptor, ->
/dev/tenstorrent number and tray."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR / "galaxy"))

import chunk_sched  # noqa: E402
import numeric_check  # noqa: E402

DESCRIPTOR = "arch: x\nchip_pci_bdfs:\n  16: 0000:c1:00.0\n  24: 0000:81:00.0\nother:\n  0: 0000:01:00.0\n"
IDS = {24: "0000:c1:00.0", 16: "0000:81:00.0"}  # /dev/tenstorrent number -> PCI address


def chip(metal):
    return dict(metal=metal, mismatched=1, max_abs_err=0.0)


class NumericChipNames(unittest.TestCase):
    def test_metal_ids_16_and_24_are_c1_tray_3_and_81_tray_4_from_the_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cluster.yaml"
            path.write_text(DESCRIPTOR)
            ttnn = mock.Mock()
            ttnn.cluster.serialize_cluster_descriptor.return_value = str(path)
            mesh = mock.Mock()
            mesh.get_device_ids.return_value = [16, 24]
            nc = numeric_check.NumericCheck(None, ttnn, mesh, 1, 1.0, 0, lambda s: None)
            nc.chips = {0: chip(16), 1: chip(24)}
            r = nc.result(IDS, chunk_sched.tray_of)
            self.assertEqual(r["map_source"], "cluster_descriptor")
            got = [(chunk_sched.short(c["pci"]), c["tray"], c["ubb"], c["dev"]) for c in r["chips"].values()]
            self.assertEqual(got, [("c1:00.0", 3, 2, 24), ("81:00.0", 4, 3, 16)])

            ttnn.cluster.serialize_cluster_descriptor.side_effect = OSError("no descriptor")
            r = nc.result(IDS, chunk_sched.tray_of)
        self.assertEqual(r["map_source"], "none")
        got = [(c["pci"], c["tray"], c["ubb"], c["dev"]) for c in r["chips"].values()]
        self.assertEqual(got, [(None, None, None, "?"), (None, None, None, "?")])

    def test_a_ccl_group_is_found_without_pci_addresses(self):
        chips = [dict(metal=m, pci=None, mismatched=2, bad_parts=["h3"]) for m in (16, 24)]
        rows = [
            dict(event="setup", mesh=[1, 2], mesh_ids=[16, 24], chips=chips),
            dict(event="verify", k=0, chips=dict(enumerate(chips))),
        ]
        groups = chunk_sched.ccl_groups(rows, chunk_sched.numeric(rows))
        self.assertEqual(groups, [("the whole mesh", ["metal16", "metal24"])])


if __name__ == "__main__":
    unittest.main()
