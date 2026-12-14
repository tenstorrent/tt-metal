# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from tests.didt.runner.chips import by_dev
from tests.didt.runner.noc_hang import noc_hang_devices
from tests.didt.runner.test_steps import CHIPS, TESTDATA

# The NOC integrity test's hang and mismatch lines, which the C++ test (tests/didt/noc_eth) prints the same; the
# runner's handling of them in gtest steps and VF sweep passes: test_gtest_noc.py
WHERE = "tests.didt.test_noc_integrity"
# k15u08 install run, nd:noc-integrity-eth: the test's own lines when chip 25's NOC wedged (slow dispatch, no triage)
HANG_LINES = (
    f"2026-12-03 22:44:57.556 | DEBUG    | {WHERE}:_wait_launch:421 - NOC integrity: waiting on chip 25 "
    "(UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0) pass 1 NOC0 batch 0\n"
    f"2026-12-03 22:44:57.668 | ERROR    | {WHERE}:_wait_launch:448 - NOC integrity: chip 25 "
    "(UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0) timed out pass 1 NOC0 batch 0: MMIO per-op timeout on PCIe device "
    "ID 17, NOC0: 4B load took 55554 us (budget=2 ms), 4 of 4 bytes remaining. (reading src eth ch 0 [idle, logical 0-0])\n"
    f"2026-12-03 22:44:57.668 | ERROR    | {WHERE}:_log_stuck_sources:475 - NOC hang: chip 25 "
    "(UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0) src eth ch 0 [idle, logical 0-0] noc 0 batch 1/3: its host read "
    "failed, progress unknown\n"
    f"2026-12-03 22:44:57.669 | ERROR    | {WHERE}:_wait_launch:452 - NOC FAILURE SUMMARY: wedged chips: chip 25 "
    "(UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0) noc 0 batch 1/3 (pass 1): 12 source(s) did not finish; host read "
    "of src eth ch 0 [idle, logical 0-0] failed\n"
)
MISMATCH_LINES = (
    f"2026-12-03 22:44:57.700 | ERROR    | {WHERE}:check:552 - NOC mismatch: chip 25 "
    "(UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0) src eth ch 0 -> dst tensix (1,2) @0x20000 noc 0: 3 words in 1 "
    "transfers, first at +0x10, expected 0xaaaaaaaa, got 0xaaaaaaab (checkerboard, iteration 4)\n"
    f"2026-12-03 22:44:57.701 | ERROR    | {WHERE}:_log_failure_summary:604 - NOC FAILURE SUMMARY (pass 1):\n"
    "chip 25 (UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0) noc 0: 1 failing pair(s), 1 source(s), 1 destination(s)\n"
    "  Isolated pairs:\n"
    "    src eth ch 0 -> dst tensix (1,2)\n"
    "=== 1 failed in 60.00s ===\n"
)


def test_noc_hang_joins_on_the_bdf_not_the_metal_id():
    # metal id 3 but the location names 0000:c2:00.0 (snapshot dev 25): the BDF names the hardware
    text = HANG_LINES.replace("chip 25 ", "chip 3 ")
    devices, warnings = noc_hang_devices(text, by_dev(CHIPS))
    assert devices == [{**CHIPS[25].as_dict(), "dev": 3, "hung": True}]
    assert warnings == ["device 3: log says bdf 0000:c2:00.0, chip snapshot says 0000:04:00.0; kept the log's"]


def test_noc_hang_without_location_joins_on_the_metal_id():
    text = HANG_LINES.replace("(UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0)", "(pci 17)")
    assert noc_hang_devices(text, by_dev(CHIPS)) == ([{**CHIPS[25].as_dict(), "hung": True}], [])
    # only the summary line, chip unknown to the snapshot: its number alone, nothing guessed
    summary = (
        "NOC FAILURE SUMMARY: wedged chips: chip 40 (pci ?) noc 1 batch 2/3 (pass 1): 3 source(s) did not finish\n"
    )
    assert noc_hang_devices(summary, by_dev(CHIPS)) == ([{"dev": 40, "hung": True}], [])


def test_noc_mismatch_only_is_no_hang():
    assert noc_hang_devices(MISMATCH_LINES, by_dev(CHIPS)) == ([], [])


def test_no_noc_lines_no_hang():
    assert noc_hang_devices((TESTDATA / "nd_report.txt").read_text(), by_dev(CHIPS)) == ([], [])
