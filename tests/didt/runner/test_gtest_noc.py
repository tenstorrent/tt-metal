# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A NOC integrity step run as a gtest (the tool tools/diagnostics/noc_integrity, check nd_report): the runner reads its
wedged-chip, ND summary and link report lines through the gtest path. The logs are real (testdata/SOURCES.txt): the
C++ test's own, and those of the Python test it replaced, whose lines it prints the same."""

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
from tests.didt.runner.test_vf_sweep import WEEKLY, _run_gtest_steps

# k15u02, NocEth.Eth next to the Python step: chip 9's L1 defect; bh-qbge-20, NocEth.EthTxns: a wait that timed out
CPP_REPORT = (TESTDATA / "noc_link_report_cpp_k15u02.txt").read_text()
CPP_FAILED = json.loads((TESTDATA / "gtest_noc_eth_k15u02.json").read_text())
CPP_HANG = (TESTDATA / "noc_hang_cpp_qbge20.txt").read_text()

# bh-qbge-20 chip 0, the tool's own lines: NocIntegrity.FromTensixUnicast, a fault injected into DRAM bank 3
TOOL_REPORT = (TESTDATA / "noc_link_report_tool_qbge20.txt").read_text()
TOOL_FAILED = json.loads((TESTDATA / "gtest_noc_tool_qbge20.json").read_text())

ETH = "nd:noc-from-eth-unicast"
TENSIX = "nd:noc-from-tensix-unicast"
SIG = "vc 2, linked, 2048 B only (1 of 16 run)"
MAXUTIL = "maxutil:all-devices"
NOC_BINARY = "build/tools/diagnostics/noc_integrity/noc_integrity"
PASSED = {"testsuites": [{"testsuite": [{"name": "FromEthUnicast", "result": "COMPLETED"}]}]}
FAILED = {
    "testsuites": [
        {"testsuite": [{"name": "FromEthUnicast", "failures": [{"failure": "1 of 4 devices non-deterministic\nmore"}]}]}
    ]
}


def _gtest_cfg(fallbacks=("noc_every_tensix",), **sweep):
    """weekly, its nd:noc-from-eth-unicast gtest step with only the named fallbacks (sweep: vf_sweep fields). The step
    has no env rerun of its own: the Tensix step's noc_every_tensix is lent to it, to test a gtest step's env rerun."""
    cfg = copy.deepcopy(WEEKLY)
    pool = {f.name: f for s in cfg.steps for f in s.fallbacks}
    for i, s in enumerate(cfg.steps):
        if s.key == ETH:
            assert (s.runner, s.ids) == ("gtest", [f"{NOC_BINARY}::NocIntegrity.FromEthUnicast"])
            own = {f.name: f for f in s.fallbacks}
            cfg.steps[i] = dataclasses.replace(
                s,
                fallbacks=[
                    dataclasses.replace(f, **sweep) if f.kind == "vf_sweep" else f
                    for f in (own.get(name) or pool[name] for name in fallbacks)
                ],
            )
    return cfg


class GtestNocShell(FakeShell):
    """The gtest binaries: their listing, then per attempt dir (log text, exit code, JSON report or None)."""

    def __call__(self, cmd, log, env, cwd, timeout):
        if "--gtest_list_tests" in cmd:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(
                "NocIntegrity.\n  FromEthUnicast\n  FromTensixUnicast\n  FromTensixMulticast\n  FromEthMulticast\n"
                "  FromHostMulticast\nNocSchedule.\n  LaunchCounts\n"
                "MeshDispatchFixture.\n  MaxUtilWorkload_AllDevices\n"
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
    rc, steps, _ = _run_gtest(tmp_path, monkeypatch, [ETH], {"nd/noc-from-eth-unicast": (CPP_HANG, 3, None)})
    s = steps[ETH]
    assert rc == 1 and (s["status"], s["reason"]) == ("HANG", "NOC hang on chip 0 (0000:01:00.0)")
    assert [(d["dev"], d["bdf"], d["hung"]) for d in s["devices"]] == [(0, "0000:01:00.0", True)]
    assert s["fallbacks"] == []  # noc_every_tensix reruns a FAIL only
    # the Python test's lines (k15u08, a real wedge on chip 25) read the same
    (tmp_path / "py").mkdir()
    _, steps, _ = _run_gtest(tmp_path / "py", monkeypatch, [ETH], {"nd/noc-from-eth-unicast": (HANG_LINES, 3, None)})
    assert steps[ETH]["devices"] == [{**CHIPS[25].as_dict(), "hung": True}]


def test_wedged_chip_lines_win_over_the_wall_timeout(tmp_path, monkeypatch):
    out = {"nd/noc-from-eth-unicast": (CPP_HANG + "\nTIMEOUT after 2400 s\n", 124, None)}
    _, steps, _ = _run_gtest(tmp_path, monkeypatch, [ETH], out)
    assert steps[ETH]["status"] == "HANG"
    (tmp_path / "t").mkdir()
    _, steps, _ = _run_gtest(
        tmp_path / "t", monkeypatch, [ETH], {"nd/noc-from-eth-unicast": ("\nTIMEOUT\n", 124, None)}
    )
    assert (steps[ETH]["status"], steps[ETH]["reason"]) == ("FAIL", "timeout after 2400 s")


def test_nd_names_the_device_with_its_link_report_then_the_env_rerun_runs(tmp_path, monkeypatch):
    out = {"nd/noc-from-eth-unicast": (CPP_REPORT, 1, CPP_FAILED)}
    rc, steps, shell = _run_gtest(tmp_path, monkeypatch, [ETH], out)
    s = steps[ETH]
    (d,) = s["devices"]
    reason = "Eth: 1 of 32 devices non-deterministic: chip 9 (UBB2 ASIC2 /dev/tenstorrent/9 0000:42:00.0)"
    assert rc == 1 and (s["status"], s["reason"]) == ("FAIL", reason)
    assert (d["dev"], d["bdf"], d["failed_checks"], d["checks"]) == (9, "0000:42:00.0", 5, 5)
    assert d["txn"] == {"mask": "0x0004", "types": "vc 2, 2048 B, the only type run"}
    (endpoint,) = d["noc_links"][0]["endpoints"]
    assert (endpoint["endpoint"], endpoint["fail"], endpoint["pairs"]) == ("tensix [logical 8-5, virtual 11-7]", 2, 10)
    (first,) = shell.workload_calls("nd/noc-from-eth-unicast")
    assert (
        "--gtest_filter=NocIntegrity.FromEthUnicast" in first["cmd"] and "--didt-workload-iterations=20" in first["cmd"]
    )
    ((name, status),) = [(f["name"], f["status"]) for f in s["fallbacks"]]
    (rerun,) = shell.workload_calls("nd/noc-from-eth-unicast_noc_every_tensix")
    assert (name, status) == ("noc_every_tensix", "PASS") and rerun["env"]["NOC_TEST_EVERY_TENSIX"] == "1"
    assert (
        "--gtest_filter=NocIntegrity.FromEthUnicast" in rerun["cmd"] and "--didt-workload-iterations=5" in rerun["cmd"]
    )


def test_the_sweep_reruns_the_binary_with_the_sweep_flags(tmp_path, monkeypatch):
    cfg = _gtest_cfg(("vf_sweep",), freqs=(800, 1200), sweep_iterations=10, margin=False)
    out = {
        "nd/noc-from-eth-unicast": (REPORT, 1, FAILED),
        "nd/noc-from-eth-unicast_vf_sweep/sweep": (SWEEP, 1, FAILED),
    }
    _, steps, shell = _run_gtest(tmp_path, monkeypatch, [ETH], out, cfg)
    (sweep,) = shell.workload_calls("nd/noc-from-eth-unicast_vf_sweep/sweep")
    assert sweep["cmd"].startswith(
        f"{tmp_path / 'repo' / NOC_BINARY} --gtest_filter=NocIntegrity.FromEthUnicast --gtest_output=json:"
    )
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


def test_the_tools_own_lines_name_the_device_and_the_dram_bank(tmp_path, monkeypatch):
    out = {"nd/noc-from-tensix-unicast": (TOOL_REPORT, 1, TOOL_FAILED)}
    rc, steps, _ = _run_gtest_steps(tmp_path, monkeypatch, [TENSIX], outcomes=out)
    s = steps[TENSIX]
    reason = "FromTensixUnicast: 1 of 1 devices non-deterministic: chip 0 (non-UBB /dev/tenstorrent/0 0000:01:00.0)"
    assert rc == 1 and (s["status"], s["reason"]) == ("FAIL", reason)
    (d,) = s["devices"]
    assert (d["dev"], d["bdf"], d["failed_checks"], d["checks"]) == (0, "0000:01:00.0", 1, 1)
    assert d["txn"] == {"mask": "0x0040", "types": "vc 2, linked, 2048 B only (1 of 16 run)"}
    # the 20 senders to every destination are the ones that write to DRAM
    assert [(e["noc"], e["fail"], e["pairs"]) for e in d["noc_links"]] == [(0, 20, 4200), (1, 20, 4200)]
    assert d["noc_links"][0]["dst"] == {"gddr-endpoint": {"fail": 20, "pairs": 160, "mask": "0x0040", "types": SIG}}
    (endpoint,) = d["noc_links"][0]["endpoints"]
    assert (endpoint["endpoint"], endpoint["fail"], endpoint["pairs"]) == ("dram bank 3", 20, 20)
