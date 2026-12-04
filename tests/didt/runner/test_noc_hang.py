# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from tests.didt.runner import test_steps
from tests.didt.runner.chips import by_dev
from tests.didt.runner.noc_hang import noc_hang_devices
from tests.didt.runner.test_steps import CHIPS, TESTDATA
from tests.didt.runner.test_vf_sweep import _run

ETH = "nd:noc-integrity-eth"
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
CRASH = (
    "E   RuntimeError: MMIO per-op timeout on PCIe device ID 17, NOC0: 4B load took 55524 us (budget=2 ms), "
    "0 of 4 bytes remaining.\n"
    "=== 1 failed in 60.00s ===\n"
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


def test_noc_hang_line_is_hang_on_its_chip(tmp_path):
    rc, steps, _ = _run(tmp_path, [ETH], outcomes={"nd/noc-integrity-eth": (HANG_LINES + CRASH, 1)})
    s = steps[ETH]
    assert rc == 1 and (s["status"], s["reason"]) == ("HANG", "NOC hang on chip 25 (0000:c2:00.0)")
    assert s["devices"] == [{**CHIPS[25].as_dict(), "hung": True}]
    assert s["details"] == ["device 25 bdf=0000:c2:00.0 tray=3 asic=2: hung"]
    # the step's only fallback sweeps ND, never a hung chip
    ((name, status, reason),) = [(f["name"], f["status"], f["reason"]) for f in s["fallbacks"]]
    assert (name, status, reason) == ("vf_sweep", "SKIP", "no device with ND to sweep")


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


def test_noc_mismatch_only_stays_fail(tmp_path):
    assert noc_hang_devices(MISMATCH_LINES, by_dev(CHIPS)) == ([], [])
    rc, steps, _ = _run(tmp_path, [ETH], outcomes={"nd/noc-integrity-eth": (MISMATCH_LINES, 1)})
    s = steps[ETH]
    assert rc == 1 and s["status"] == "FAIL" and not any(d.get("hung") for d in s["devices"])


def test_no_noc_lines_unchanged(tmp_path):
    assert noc_hang_devices((TESTDATA / "nd_report.txt").read_text(), by_dev(CHIPS)) == ([], [])
    # a plain MMIO crash without the test's hang lines stays the FAIL it was
    rc, steps, _ = _run(tmp_path, [ETH], outcomes={"nd/noc-integrity-eth": (CRASH, 1)})
    s = steps[ETH]
    assert rc == 1 and (s["status"], s["devices"]) == ("FAIL", [])
    assert s["reason"].startswith("RuntimeError: MMIO per-op timeout on PCIe device ID 17")


def test_each_chip_noc_hang_is_hang_on_that_chip(tmp_path, monkeypatch):
    # a per-chip child calls itself chip 0; its location still carries the real BDF
    child = HANG_LINES.replace("chip 25 ", "chip 0 ").replace(
        "UBB3 ASIC2 /dev/tenstorrent/17 0000:c2:00.0", "UBB1 ASIC6 /dev/tenstorrent/5 0000:06:00.0"
    )
    monkeypatch.setitem(test_steps.CHIP_LOGS, "noc_hang", (child + CRASH, 1))
    _, steps, _, _, run_dir = test_steps._run(
        tmp_path, only=["nd:mcast-ack-duty"], outcomes={"nd/mcast-ack-duty": {5: "noc_hang"}}
    )
    s = steps["nd:mcast-ack-duty"]
    assert (s["status"], s["reason"]) == ("HANG", "hung on 1/32 chips")
    assert s["devices"] == [{**CHIPS[5].as_dict(), "hung": True}]
    assert "chip 5 HANG NOC hang on chip 5 (0000:06:00.0)" in (run_dir / "nd/mcast-ack-duty/log").read_text()
