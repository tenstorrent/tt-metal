# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from tests.didt.runner.checks import sweep_last_step, sweep_points
from tests.didt.runner.chips import by_dev
from tests.didt.runner.devices import nd_report_devices
from tests.didt.runner.noc_hang import noc_hang_devices
from tests.didt.runner.noc_report import add_noc_links, noc_link_report
from tests.didt.runner.test_steps import CHIPS, TESTDATA
from tests.didt.runner.test_vf_sweep import _run_gtest_steps

NOC = "nd:noc-from-tensix-unicast"  # a gtest step of the NOC integrity tool (tools/diagnostics/noc_integrity)
# The reports below are the Python NOC test's, which the tool replaced and whose lines it prints the same
REPORT = (TESTDATA / "noc_link_report_qbge20.txt").read_text()
ALL_FAIL = (TESTDATA / "noc_link_report_all_fail_qbge20.txt").read_text()
SOME_ROUTES = (TESTDATA / "noc_link_report_k15u08.txt").read_text()
MCAST = (TESTDATA / "noc_mcast_link_report_qbge20.txt").read_text()
MCAST_STEP = "nd:noc-from-tensix-multicast"
SWEEP = (TESTDATA / "vf_sweep_noc_qbge20.txt").read_text()
WEDGE = (TESTDATA / "noc_hang_vf_sweep_qbge20.txt").read_text()
SIGNATURE = "vc 2, linked, 2048 B only (1 of 16 run)"


def _counts(k, n, mask="0x0040", types=SIGNATURE):
    return {"fail": k, "pairs": n, "mask": mask, "types": types}


def test_the_link_report_names_the_endpoint_and_the_type():
    # The injected fault: vc 2, linked, 2048 B into DRAM bank 3, from all 12 Ethernet sources, on both NOCs
    def noc(n):
        return {
            "noc": n,
            **_counts(12, 1740),
            "dst": {"gddr-endpoint": _counts(12, 96)},
            "src": {"eth": _counts(12, 1740)},
            "endpoints": [{"side": "dst", "endpoint": "dram bank 3", **_counts(12, 12)}],
            "endpoints_failing": 1,
        }

    assert noc_link_report(REPORT) == {
        0: {"noc_links": [noc(0), noc(1)], "txn": {"mask": "0x0040", "types": SIGNATURE}}
    }


def test_every_pair_failing_gives_kinds_and_no_endpoint():
    only = "vc 2, 2048 B, the only type run"
    (report,) = noc_link_report(ALL_FAIL).values()
    for n, entry in enumerate(report["noc_links"]):
        assert (entry["noc"], entry["fail"], entry["pairs"], entry["endpoints"], entry["endpoints_failing"]) == (
            n,
            580,
            580,
            [],
            0,
        )
        assert sorted(entry["dst"]) == ["arc", "eth", "gddr-endpoint", "pcie", "tensix", "x280"]
        assert entry["src"] == {"tensix": _counts(580, 580, "0x0004", only)}
    assert report["txn"] == {"mask": "0x0004", "types": only}


def test_a_tile_that_fails_on_some_routes_is_named():
    # k15u08's known faults: 2 of the 4 Tensix corners fail into one Ethernet tile per chip, on NOC1 only
    only = "vc 2, 2048 B, the only type run"
    tiles = {2: "eth ch 5 [active]", 8: "eth ch 1 [idle]", 18: "eth ch 4 [active]"}
    report = noc_link_report(SOME_ROUTES)
    assert sorted(report) == sorted(tiles)
    for chip, tile in tiles.items():
        (link,) = report[chip]["noc_links"]
        assert (link["noc"], link["fail"], link["pairs"], link["dst"], link["src"]) == (
            1,
            2,
            612,
            {"eth": _counts(2, 40, "0x0004", only)},
            {"tensix": _counts(2, 612, "0x0004", only)},
        )
        # each corner fails into the tile once, so no source is listed
        assert link["endpoints"] == [{"side": "dst", "endpoint": tile, **_counts(2, 4, "0x0004", only)}]
        assert link["endpoints_failing"] == 1


def test_a_multicast_fault_is_named_by_shape_tile_and_type():
    # A test-only fault on one multicast type (vc 4, loopback, linked, 2048 B) into core 2-2: loopback runs only where the
    # sender is inside its rectangle, so 7 of the 904 cores read back fail on each NOC, all at that tile
    sig = "vc 4, linked, 2048 B, loopback only (1 of 16 run)"
    (report,) = noc_link_report(MCAST).values()
    for n, link in enumerate(report["noc_links"]):
        assert (link["noc"], link["fail"], link["pairs"], link["mask"]) == (n, 7, 904, "0x400000")
        assert link["dst"] == {"tensix-mcast": _counts(7, 904, "0x400000", sig)}
        assert link["shape"] == {
            "column leak": _counts(1, 4, "0x400000", sig),
            "grid": _counts(4, 476, "0x400000", sig),
            "row": _counts(2, 44, "0x400000", sig),
        }
        tile = {"side": "dst", "endpoint": "tensix [logical 1-0, virtual 2-2]", **_counts(7, 11, "0x400000", sig)}
        assert link["endpoints"][0] == tile and link["endpoints_failing"] == 3
    assert report["txn"] == {"mask": "0x400000", "types": sig}


def test_the_multicast_step_status_has_its_shapes(tmp_path, monkeypatch):
    out = {"nd/noc-from-tensix-multicast": (MCAST, 1)}
    _, steps, _ = _run_gtest_steps(tmp_path, monkeypatch, [MCAST_STEP], outcomes=out)
    s = steps[MCAST_STEP]
    (d,) = s["devices"]
    assert s["status"] == "FAIL" and d["noc_links"][1]["shape"]["grid"]["fail"] == 4


def test_the_nd_device_carries_its_link_report():
    devices, _ = nd_report_devices(REPORT, by_dev(CHIPS))
    add_noc_links(devices, REPORT)
    (d,) = devices
    assert (d["dev"], d["bdf"], d["failed_checks"], d["checks"]) == (0, "0000:01:00.0", 5, 5)
    assert d["txn"] == {"mask": "0x0040", "types": SIGNATURE} and [e["noc"] for e in d["noc_links"]] == [0, 1]
    # a per-chip child calls itself chip 0: its only report goes to the parent's chip
    devices, _ = nd_report_devices(REPORT, by_dev(CHIPS), dev_override=16)
    add_noc_links(devices, REPORT, dev_override=16)
    assert devices[0]["dev"] == 16 and devices[0]["txn"]["mask"] == "0x0040"


def test_a_noc_step_status_has_the_link_report(tmp_path, monkeypatch):
    _, steps, _ = _run_gtest_steps(tmp_path, monkeypatch, [NOC], outcomes={"nd/noc-from-tensix-unicast": (REPORT, 1)})
    s = steps[NOC]
    (d,) = s["devices"]
    assert s["status"] == "FAIL" and d["noc_links"][0]["endpoints"][0]["endpoint"] == "dram bank 3"
    assert d["txn"] == {"mask": "0x0040", "types": SIGNATURE}


def test_each_sweep_point_ends_with_a_check():
    # 10 passes per point and a check every 5: passes 0, 5 and 9 of each point are checked (0 and 5 only, before)
    assert [(p["mhz"], p["offset"], p["k"], p["n"]) for p in sweep_points(SWEEP)] == [(800, 0, 3, 3), (1200, 0, 3, 3)]
    assert ": 6/6 checks;" in SWEEP


def test_a_real_noc_hang_in_a_sweep():
    hung, _ = noc_hang_devices(WEDGE, by_dev(CHIPS))
    assert [(d["dev"], d["bdf"], d["hung"]) for d in hung] == [(0, "0000:01:00.0", True)]
    assert sweep_last_step(WEDGE) == (1, 1)
    # released before the test exits; the hung point is in the early summary with no checks, which the runner drops
    assert "VF sweep: released the forced AICLK and VDD on devices [0]" in WEDGE
    assert [(p["mhz"], p["k"], p["n"]) for p in sweep_points(WEDGE)] == [(1200, 0, 0)]
