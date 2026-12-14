# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A NOC integrity step run as a gtest (tests/didt/noc_eth, the C++ Ethernet cases, check nd_report): the runner reads
its wedged-chip, ND summary and link report lines through the gtest path, as it does from the Python test. The logs
are real: the C++ test's own (testdata/SOURCES.txt), and the Python test's, whose lines the C++ test prints the same."""

import copy
import dataclasses
import json
import re
from pathlib import Path

from tests.didt.runner import steps as steps_mod
from tests.didt.runner.steps import run
from tests.didt.runner.test_noc_hang import HANG_LINES
from tests.didt.runner.test_noc_report import REPORT, SWEEP
from tests.didt.runner.test_steps import CHIPS, TESTDATA, FakeShell
from tests.didt.runner.test_vf_sweep import FREQS, WEEKLY, _name, hung_sweep_log, mesh_sweep_log

# k15u02, NocEth.Eth next to the Python step: chip 9's L1 defect; bh-qbge-20, NocEth.EthTxns: a wait that timed out
CPP_REPORT = (TESTDATA / "noc_link_report_cpp_k15u02.txt").read_text()
CPP_FAILED = json.loads((TESTDATA / "gtest_noc_eth_k15u02.json").read_text())
CPP_HANG = (TESTDATA / "noc_hang_cpp_qbge20.txt").read_text()

ETH = "nd:noc-integrity-eth"
MAXUTIL = "maxutil:all-devices"
NOC_BINARY = "build/test/didt/unit_tests_didt_noc_eth"
PASSED = {"testsuites": [{"testsuite": [{"name": "Eth", "result": "COMPLETED"}]}]}
FAILED = {
    "testsuites": [
        {"testsuite": [{"name": "Eth", "failures": [{"failure": "1 of 4 devices non-deterministic\nmore"}]}]}
    ]
}


def _gtest_cfg(fallbacks=("noc_all_txns",), **sweep):
    """weekly, its nd:noc-integrity-eth gtest step keeping only the named fallbacks (sweep: vf_sweep fields)."""
    cfg = copy.deepcopy(WEEKLY)
    for i, s in enumerate(cfg.steps):
        if s.key == ETH:
            assert (s.runner, s.ids) == ("gtest", [f"{NOC_BINARY}::NocEth.Eth"])
            cfg.steps[i] = dataclasses.replace(
                s,
                fallbacks=[
                    dataclasses.replace(f, **sweep) if f.kind == "vf_sweep" else f
                    for f in s.fallbacks
                    if f.name in fallbacks
                ],
            )
    return cfg


class GtestNocShell(FakeShell):
    """The gtest binaries: their listing, then per attempt dir (log text, exit code, JSON report or None)."""

    def __call__(self, cmd, log, env, cwd, timeout):
        if "--gtest_list_tests" in cmd:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(
                "NocEth.\n  Eth\n  EthTxns\n  EthMcast\nMeshDispatchFixture.\n  MaxUtilWorkload_AllDevices\n"
            )
            return 0
        report = re.search(r"--gtest_output=json:(\S+)", cmd)
        if not report:
            return super().__call__(cmd, log, env, cwd, timeout)
        self.calls.append({"cmd": cmd, "log": log, "env": env, "timeout": timeout})
        log.parent.mkdir(parents=True, exist_ok=True)
        text, rc, doc = self.outcomes.get(str(log.parent.relative_to(self.run_dir)), ("", 0, PASSED))
        log.write_text(text)
        if doc is not None:
            Path(report[1]).write_text(json.dumps(doc))
        return rc


def _run_gtest(tmp_path, monkeypatch, only, outcomes, cfg=None):
    repo = tmp_path / "repo"
    for binary in (NOC_BINARY, "build/test/didt/unit_tests_didt_max_util"):
        (repo / binary).parent.mkdir(parents=True, exist_ok=True)
        (repo / binary).write_text("")
    monkeypatch.setattr(steps_mod, "REPO", repo)
    run_dir = tmp_path / "LOG_2026_12_10_12_00_host_abcdef12345"
    run_dir.mkdir()
    shell = GtestNocShell(run_dir, outcomes=outcomes)
    rc = run(cfg or _gtest_cfg(), run_dir, CHIPS, set(only), set(), False, shell=shell, shell_all=shell.all)
    doc = json.loads((run_dir / "status.json").read_text())
    return rc, {s["key"]: s for s in doc["steps"]}, shell


def test_a_wedged_chip_is_hang_on_that_chip_without_a_json_report(tmp_path, monkeypatch):
    rc, steps, _ = _run_gtest(tmp_path, monkeypatch, [ETH], {"nd/noc-integrity-eth": (CPP_HANG, 3, None)})
    s = steps[ETH]
    assert rc == 1 and (s["status"], s["reason"]) == ("HANG", "NOC hang on chip 0 (0000:01:00.0)")
    assert [(d["dev"], d["bdf"], d["hung"]) for d in s["devices"]] == [(0, "0000:01:00.0", True)]
    assert s["fallbacks"] == []  # noc_all_txns reruns a FAIL only
    # the Python test's lines (k15u08, a real wedge on chip 25) read the same
    (tmp_path / "py").mkdir()
    _, steps, _ = _run_gtest(tmp_path / "py", monkeypatch, [ETH], {"nd/noc-integrity-eth": (HANG_LINES, 3, None)})
    assert steps[ETH]["devices"] == [{**CHIPS[25].as_dict(), "hung": True}]


def test_wedged_chip_lines_win_over_the_wall_timeout(tmp_path, monkeypatch):
    out = {"nd/noc-integrity-eth": (CPP_HANG + "\nTIMEOUT after 2400 s\n", 124, None)}
    _, steps, _ = _run_gtest(tmp_path, monkeypatch, [ETH], out)
    assert steps[ETH]["status"] == "HANG"
    (tmp_path / "t").mkdir()
    _, steps, _ = _run_gtest(tmp_path / "t", monkeypatch, [ETH], {"nd/noc-integrity-eth": ("\nTIMEOUT\n", 124, None)})
    assert (steps[ETH]["status"], steps[ETH]["reason"]) == ("FAIL", "timeout after 2400 s")


def test_nd_names_the_device_with_its_link_report_then_the_env_rerun_runs(tmp_path, monkeypatch):
    out = {"nd/noc-integrity-eth": (CPP_REPORT, 1, CPP_FAILED)}
    rc, steps, shell = _run_gtest(tmp_path, monkeypatch, [ETH], out)
    s = steps[ETH]
    (d,) = s["devices"]
    reason = "Eth: 1 of 32 devices non-deterministic: chip 9 (UBB2 ASIC2 /dev/tenstorrent/9 0000:42:00.0)"
    assert rc == 1 and (s["status"], s["reason"]) == ("FAIL", reason)
    assert (d["dev"], d["bdf"], d["failed_checks"], d["checks"]) == (9, "0000:42:00.0", 5, 5)
    assert d["txn"] == {"mask": "0x0004", "types": "vc 2, 2048 B, the only type run"}
    (endpoint,) = d["noc_links"][0]["endpoints"]
    assert (endpoint["endpoint"], endpoint["fail"], endpoint["pairs"]) == ("tensix [logical 8-5, virtual 11-7]", 2, 10)
    (first,) = shell.workload_calls("nd/noc-integrity-eth")
    assert "--gtest_filter=NocEth.Eth" in first["cmd"] and "--didt-workload-iterations=20" in first["cmd"]
    ((name, status),) = [(f["name"], f["status"]) for f in s["fallbacks"]]
    (rerun,) = shell.workload_calls("nd/noc-integrity-eth_noc_all_txns")
    assert (name, status) == ("noc_all_txns", "PASS") and rerun["env"]["NOC_TEST_TXN_MASK"] == "0xffff"
    assert "--gtest_filter=NocEth.Eth" in rerun["cmd"]


def test_the_sweep_reruns_the_binary_with_the_sweep_flags(tmp_path, monkeypatch):
    cfg = _gtest_cfg(("vf_sweep",), freqs=(800, 1200), sweep_iterations=10, margin=False)
    out = {"nd/noc-integrity-eth": (REPORT, 1, FAILED), "nd/noc-integrity-eth_vf_sweep/sweep": (SWEEP, 1, FAILED)}
    _, steps, shell = _run_gtest(tmp_path, monkeypatch, [ETH], out, cfg)
    (sweep,) = shell.workload_calls("nd/noc-integrity-eth_vf_sweep/sweep")
    assert sweep["cmd"].startswith(f"{tmp_path / 'repo' / NOC_BINARY} --gtest_filter=NocEth.Eth --gtest_output=json:")
    assert sweep["cmd"].endswith(
        "--didt-workload-iterations=20 --determinism-check-interval=5 --didt-vf-sweep=800,1200 --sweep-iterations=10 "
        "--vf-sweep-devices=0"
    )
    (fb,) = steps[ETH]["fallbacks"]
    assert fb["name"] == "vf_sweep" and [(p["mhz"], p["offset"], p["k"], p["n"]) for p in fb["points"]] == [
        (800, 0, 3, 3),
        (1200, 0, 3, 3),
    ]


def test_a_gtest_check_step_still_reads_no_nd_devices(tmp_path, monkeypatch):
    rc, steps, _ = _run_gtest(tmp_path, monkeypatch, [MAXUTIL], {"maxutil/all-devices": (REPORT, 1, FAILED)})
    s = steps[MAXUTIL]
    assert rc == 1 and s["status"] == "FAIL" and s["devices"] == []


def test_a_noc_hang_in_a_sweep_pass_is_that_passes_hang_at_its_point(tmp_path, monkeypatch):
    # ND on chip 25 in the screen; its sweep wedges chip 25 in the second step (1000 MHz): the test names the chip in
    # its own lines and exits 3, with no JSON report and no triage CSV
    out = {
        "nd/noc-integrity-eth": (mesh_sweep_log([800], (0,), [25], {(25, 800, 0): 1}), 1, FAILED),
        "nd/noc-integrity-eth_vf_sweep/sweep": (hung_sweep_log(FREQS, 2) + HANG_LINES, 3, None),
    }
    _, steps, shell = _run_gtest(tmp_path, monkeypatch, [ETH], out, cfg=_gtest_cfg(fallbacks=("vf_sweep",)))
    sw = steps[ETH]["fallbacks"][0]
    hung_at = {"mhz": 1000, "offset": 0, "pass": "sweep", "devices": [25], "chips": [_name(25)], "this_chip": True}
    assert (sw["name"], sw["status"], sw["verdict"], sw["hung_at"]) == ("vf_sweep", "HANG", "HANG", hung_at)
    assert sw["reason"] == f"hang in the sweep pass at 1000 MHz VDD +0 mV (triage: {_name(25)})"
    assert sw["devices"] == [{**CHIPS[25].as_dict(), "hung": True}]
    assert not shell.workload_calls("nd/noc-integrity-eth_vf_sweep/margin")


def test_a_noc_fail_runs_the_sweep_then_the_diagnostic_rerun(tmp_path, monkeypatch):
    out = {
        "nd/noc-integrity-eth": (mesh_sweep_log([800], (0,), [25], {(25, 800, 0): 1}), 1, FAILED),
        "nd/noc-integrity-eth_vf_sweep/sweep": (mesh_sweep_log(FREQS, (0,), [25], failed=False), 0, PASSED),
    }
    cfg = _gtest_cfg(fallbacks=("vf_sweep", "noc_all_txns"))
    _, steps, shell = _run_gtest(tmp_path, monkeypatch, [ETH], out, cfg=cfg)
    s = steps[ETH]
    assert s["status"] == "FAIL"  # the first attempt's: the diagnostic rerun never changes it
    # no ND at any clock in the sweep: not reproduced; then all 16 transaction types
    assert [(f["name"], f["status"]) for f in s["fallbacks"]] == [("vf_sweep", "WARN"), ("noc_all_txns", "PASS")]
    (txns,) = shell.workload_calls("nd/noc-integrity-eth_noc_all_txns")
    assert txns["env"]["NOC_TEST_TXN_MASK"] == "0xffff" and "--gtest_filter=NocEth.Eth" in txns["cmd"]


def test_the_hung_points_early_summary_is_no_measurement(tmp_path, monkeypatch):
    # The test logs the steps that ran before it exits: the hung one (1000 MHz) with 0 checks, in the real line format
    summary = (
        "  AICLK   800 MHz VDD +  0 mV dev 25 | ND 0/20 [0%-16%] | VCORE set 713 mV | during step VCORE 712/713/713 mV, "
        "temp 38.4/39.2/39.6 C, TDC 37/39/40 A, TDP 26/27/28 W | 143 updates, clock held in 143\n"
        "  AICLK  1000 MHz VDD +  0 mV dev 25 | ND 0/0 [0%-100%] | VCORE set 772 mV | during step VCORE 772/772/772 mV, "
        "temp 39.4/39.6/39.6 C, TDC 54/55/57 A, TDP 41/42/44 W | 3 updates, clock held in 3\n"
    )
    out = {
        "nd/noc-integrity-eth": (mesh_sweep_log([800], (0,), [25], {(25, 800, 0): 1}), 1, FAILED),
        "nd/noc-integrity-eth_vf_sweep/sweep": (hung_sweep_log(FREQS, 2) + HANG_LINES + summary, 3, None),
    }
    _, steps, _ = _run_gtest(tmp_path, monkeypatch, [ETH], out, cfg=_gtest_cfg(fallbacks=("vf_sweep",)))
    sw = steps[ETH]["fallbacks"][0]
    assert [(p["mhz"], p["result"], p.get("n")) for p in sw["points"]] == [(800, "PASS", 20), (1000, "HANG", None)]
