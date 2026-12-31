# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from tests.didt.runner import test_steps
from tests.didt.runner.chips import by_dev
from tests.didt.runner.noc_hang import noc_hang_devices
from tests.didt.runner.test_steps import CHIPS, TESTDATA
from tests.didt.runner.test_vf_sweep import FREQS, _name, _run_gtest_steps, hung_sweep_log, mesh_sweep_log

NOC = "nd:noc-from-tensix-unicast"  # a gtest step of the NOC integrity tool (tools/diagnostics/noc_integrity)
# The lines below are the Python NOC test's, which the tool replaced: it prints the same messages after its own
# tt-logger prefix (testdata/noc_hang_cpp_qbge20.txt is the C++ format)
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
# The same crash in the tool: gtest's failure for an exception out of the test body, in its JSON report
MMIO = "MMIO per-op timeout on PCIe device ID 17, NOC0: 4B load took 55524 us (budget=2 ms), 0 of 4 bytes remaining."
CRASH_REPORT = {
    "testsuites": [
        {
            "testsuite": [
                {
                    "name": "FromTensixUnicast",
                    "failures": [
                        {"failure": f'unknown file\nC++ exception with description "{MMIO}" thrown in the test body.'}
                    ],
                }
            ]
        }
    ]
}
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


def test_noc_hang_line_is_hang_on_its_chip(tmp_path, monkeypatch):
    rc, steps, _ = _run_gtest_steps(
        tmp_path, monkeypatch, [NOC], outcomes={"nd/noc-from-tensix-unicast": (HANG_LINES, 3, None)}
    )
    s = steps[NOC]
    assert rc == 1 and (s["status"], s["reason"]) == ("HANG", "NOC hang on chip 25 (0000:c2:00.0)")
    assert s["devices"] == [{**CHIPS[25].as_dict(), "hung": True}]
    assert s["details"] == ["device 25 bdf=0000:c2:00.0 tray=3 asic=2: hung"]
    # the step's only fallback sweeps ND, never a hung chip
    ((name, status, reason),) = [(f["name"], f["status"], f["reason"]) for f in s["fallbacks"]]
    assert (name, status, reason) == ("vf_sweep", "SKIP", "the first attempt hung; only ND without a hang is swept")


MCAST_STEP = "nd:noc-from-tensix-multicast"
# k15u02 install run LOG_2026_12_08_20_54_bh-glx-803-k15u02_32a4ac97220, nd:noc-integrity-tensix-mcast: chip 9's Tensix
# 11-7 (a tray with an L1 defect) halted on an L1 double-bit error, which the test's hang lines name, then it exited
ECC_HANG_LINES = (
    f"2026-12-08 21:01:08.718 | ERROR    | {WHERE}:_wait_launch:970 - NOC integrity: chip 9 "
    "(UBB2 ASIC2 /dev/tenstorrent/9 0000:42:00.0) timed out pass 1 NOC0 batch 0: 1 source(s) not finished after 158 s, "
    "first tensix [logical 8-5, virtual 11-7]\n"
    f"2026-12-08 21:01:08.720 | ERROR    | {WHERE}:_log_stuck_sources:1073 - NOC hang: chip 9 "
    "(UBB2 ASIC2 /dev/tenstorrent/9 0000:42:00.0) src tensix [logical 8-5, virtual 11-7] noc 0 batch 1/3: never started "
    "(its results of this launch were never written); its BRISC is halted on an L1 double-bit error at bank 31 row 5 "
    "(L1 0xbf0) (program 0, L1 DBE count 1, L1 SBE count 0)\n"
    f"2026-12-08 21:01:08.720 | ERROR    | {WHERE}:_wait_launch:974 - NOC FAILURE SUMMARY: wedged chips: chip 9 "
    "(UBB2 ASIC2 /dev/tenstorrent/9 0000:42:00.0) noc 0 batch 1/3 (pass 1): 1 source(s) did not finish; L1 ECC halt on "
    "src tensix [logical 8-5, virtual 11-7]\n"
    f"2026-12-08 21:01:08.720 | ERROR    | {WHERE}:_exit_wedged:992 - NOC integrity: exiting (rc 3) without closing the "
    "mesh: chip 9 (UBB2 ASIC2 /dev/tenstorrent/9 0000:42:00.0) is wedged and closing would wait on it forever; reset "
    "the boards before the next run\n"
)


def test_an_l1_ecc_halt_in_the_hang_lines_is_still_a_hang_on_its_chip(tmp_path, monkeypatch):
    out = {"nd/noc-from-tensix-multicast": (ECC_HANG_LINES, 3)}
    rc, steps, _ = _run_gtest_steps(tmp_path, monkeypatch, [MCAST_STEP], outcomes=out)
    s = steps[MCAST_STEP]
    assert rc == 1 and (s["status"], s["reason"]) == ("HANG", "NOC hang on chip 9 (0000:42:00.0)")
    assert s["devices"] == [{**CHIPS[9].as_dict(), "hung": True}]
    ((name, status, reason),) = [(f["name"], f["status"], f["reason"]) for f in s["fallbacks"]]
    assert (name, status, reason) == ("vf_sweep", "SKIP", "the first attempt hung; only ND without a hang is swept")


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


def test_noc_mismatch_only_stays_fail(tmp_path, monkeypatch):
    assert noc_hang_devices(MISMATCH_LINES, by_dev(CHIPS)) == ([], [])
    out = {"nd/noc-from-tensix-unicast": (MISMATCH_LINES, 1)}
    rc, steps, _ = _run_gtest_steps(tmp_path, monkeypatch, [NOC], outcomes=out)
    s = steps[NOC]
    assert rc == 1 and s["status"] == "FAIL" and not any(d.get("hung") for d in s["devices"])


def test_no_noc_lines_unchanged(tmp_path, monkeypatch):
    assert noc_hang_devices((TESTDATA / "nd_report.txt").read_text(), by_dev(CHIPS)) == ([], [])
    # a plain MMIO crash without the test's hang lines stays the FAIL it was
    out = {"nd/noc-from-tensix-unicast": ("", 1, CRASH_REPORT)}
    rc, steps, _ = _run_gtest_steps(tmp_path, monkeypatch, [NOC], outcomes=out)
    s = steps[NOC]
    assert rc == 1 and (s["status"], s["devices"]) == ("FAIL", [])
    assert s["reason"] == f'FromTensixUnicast: C++ exception with description "{MMIO}" thrown in the test body.'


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


def test_a_noc_hang_in_a_sweep_pass_is_that_passes_hang_at_its_point(tmp_path, monkeypatch):
    # ND on chip 25 in the screen; its sweep wedges chip 25 in the second step (1000 MHz): the test names the chip in
    # its own lines and exits 3, with no triage CSV. Without these lines the pass looked like one with no summary.
    first = (mesh_sweep_log([800], (0,), [25], {(25, 800, 0): 1}), 1)
    sweep = (hung_sweep_log(FREQS, 2) + HANG_LINES, 3)
    out = {"nd/noc-from-tensix-unicast": first, "nd/noc-from-tensix-unicast_vf_sweep/sweep": sweep}
    _, steps, shell = _run_gtest_steps(tmp_path, monkeypatch, [NOC], outcomes=out)
    sw = steps[NOC]["fallbacks"][0]
    hung_at = {"mhz": 1000, "offset": 0, "pass": "sweep", "devices": [25], "chips": [_name(25)], "this_chip": True}
    assert (sw["name"], sw["status"], sw["verdict"], sw["hung_at"]) == ("vf_sweep", "HANG", "HANG", hung_at)
    assert sw["reason"] == f"hang in the sweep pass at 1000 MHz VDD +0 mV (triage: {_name(25)})"
    assert sw["devices"] == [{**CHIPS[25].as_dict(), "hung": True}]
    assert not shell.workload_calls("nd/noc-from-tensix-unicast_vf_sweep/margin")


def test_a_noc_fail_runs_the_sweep_then_the_diagnostic_reruns(tmp_path, monkeypatch):
    first = (mesh_sweep_log([800], (0,), [25], {(25, 800, 0): 1}), 1)
    clean_sweep = (mesh_sweep_log(FREQS, (0,), [25], failed=False), 0)
    out = {"nd/noc-from-tensix-unicast": first, "nd/noc-from-tensix-unicast_vf_sweep/sweep": clean_sweep}
    _, steps, shell = _run_gtest_steps(tmp_path, monkeypatch, [NOC], outcomes=out)
    s = steps[NOC]
    assert s["status"] == "FAIL"  # the first attempt's: the diagnostic reruns never change it
    assert [(f["name"], f["status"]) for f in s["fallbacks"]] == [
        ("vf_sweep", "WARN"),  # no ND at any clock in the sweep: not reproduced
        ("noc_every_tensix", "PASS"),
    ]
    (every,) = shell.workload_calls("nd/noc-from-tensix-unicast_noc_every_tensix")
    assert every["env"]["NOC_TEST_EVERY_TENSIX"] == "1" and "NOC_TEST_TXN_MASK" not in every["env"]
    # the step's own opts, then the rerun's: its 5 passes come last, so they win
    assert every["cmd"].index("--didt-workload-iterations=20") < every["cmd"].index("--didt-workload-iterations=5")


def test_the_hung_points_early_summary_is_no_measurement(tmp_path, monkeypatch):
    # The test logs the steps that ran before it exits: the hung one (1000 MHz) with 0 checks, in the real line format
    summary = (
        "  AICLK   800 MHz VDD +  0 mV dev 25 | ND 0/20 [0%-16%] | VCORE set 713 mV | during step VCORE 712/713/713 mV, "
        "temp 38.4/39.2/39.6 C, TDC 37/39/40 A, TDP 26/27/28 W | 143 updates, clock held in 143\n"
        "  AICLK  1000 MHz VDD +  0 mV dev 25 | ND 0/0 [0%-100%] | VCORE set 772 mV | during step VCORE 772/772/772 mV, "
        "temp 39.4/39.6/39.6 C, TDC 54/55/57 A, TDP 41/42/44 W | 3 updates, clock held in 3\n"
    )
    first = (mesh_sweep_log([800], (0,), [25], {(25, 800, 0): 1}), 1)
    sweep = (hung_sweep_log(FREQS, 2) + HANG_LINES + summary, 3)
    _, steps, _ = _run_gtest_steps(
        tmp_path,
        monkeypatch,
        [NOC],
        outcomes={
            "nd/noc-from-tensix-unicast": first,
            "nd/noc-from-tensix-unicast_vf_sweep/sweep": sweep,
        },
    )
    sw = steps[NOC]["fallbacks"][0]
    assert [(p["mhz"], p["result"], p.get("n")) for p in sw["points"]] == [(800, "PASS", 20), (1000, "HANG", None)]
