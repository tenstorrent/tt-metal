# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import json
import re
from pathlib import Path

from tests.didt.runner import steps as steps_mod
from tests.didt.runner.checks import Status, classify_gtest, gtest_listed, margin_verdict, sweep_last_step, sweep_points
from tests.didt.runner.config import load
from tests.didt.runner.steps import run
from tests.didt.runner.test_steps import CHIP_LOGS, CHIPS, ND_CHILD, TESTDATA, FakeShell

WEEKLY = load(Path(__file__).parents[1] / "runner_configs" / "weekly.json")
REAL = (TESTDATA / "vf_sweep_c10u08.log").read_text()
POINT = re.compile(r"(AICLK\s+(\d+) MHz VDD \+\s*(\d+) mV dev 0 \| ND )\d+/\d+")


def sweep_log(offsets=(0,), nd=None, n=20, summary="1 passed in 9.00s") -> str:
    """The real c10u08 sweep log, only the points at offsets kept and ND k/n set: nd = {(mhz, offset): k}."""
    nd = nd or {}
    out = []
    for line in REAL.splitlines():
        m = POINT.search(line)
        if m:
            mhz, off = int(m[2]), int(m[3])
            if off not in offsets:
                continue
            line = POINT.sub(lambda x: f"{x[1]}{nd.get((mhz, off), 0)}/{n}", line)
        if "passed in" in line:
            line = f"=== {summary} ==="
        out.append(line)
    return "\n".join(out) + "\n" + (ND_CHILD if nd else "")


def hung_sweep_log(steps_started: int) -> str:
    """A sweep killed by the hang hook: step lines up to the one that hung, no summary."""
    lines = [l for l in REAL.splitlines() if "VF sweep: step" in l]
    return "\n".join(lines[:steps_started]) + "\n"


CHIP_LOGS |= {
    "sweep_clean": (sweep_log(), 0),
    "sweep_nd1350": (sweep_log(nd={(1350, 0): 12}, summary="1 failed in 9.00s"), 1),
    "margin_marginal": (sweep_log((0, 25, 50), {(1350, 0): 20, (1350, 25): 3}, summary="1 failed in 9.00s"), 1),
    "margin_defect": (sweep_log((0, 25, 50), {(1350, 0): 20, (1350, 25): 19, (1350, 50): 18}, summary="1 failed"), 1),
    "sweep_hung": (hung_sweep_log(1), -9),
}


def _run(tmp_path, only, **fake):
    run_dir = tmp_path / "LOG_2026_11_29_04_00_host_abcdef12345"
    run_dir.mkdir()
    shell = FakeShell(run_dir, **fake)
    rc = run(WEEKLY, run_dir, CHIPS, set(only), set(), False, shell=shell, shell_all=shell.all)
    doc = json.loads((run_dir / "status.json").read_text())
    return rc, {s["key"]: s for s in doc["steps"]}, shell


def test_sweep_points_from_real_log():
    pts = sweep_points(REAL)
    assert [(p["mhz"], p["offset"], p["vcore"], p["k"], p["n"]) for p in pts] == [
        (800, 0, 724, 0, 2),
        (800, 25, 750, 0, 2),
        (800, 50, 775, 0, 2),
        (1350, 0, 821, 0, 2),
        (1350, 25, 845, 0, 2),
        (1350, 50, 870, 0, 2),
    ]
    assert pts[3]["vcore_min"] == 755
    assert sweep_last_step(REAL) == (6, 6) and sweep_last_step("no sweep\n") is None


def test_margin_verdict():
    pt = lambda off, k, n=20: {"mhz": 1350, "offset": off, "k": k, "n": n}
    assert margin_verdict([pt(0, 20), pt(25, 5), pt(50, 0)], 1350) == "MARGINAL"
    assert margin_verdict([pt(0, 20), pt(25, 19), pt(50, 20)], 1350) == "DEFECT"
    assert margin_verdict([pt(0, 0), pt(50, 0)], 1350) == "NOT_REPRODUCED"
    assert margin_verdict([pt(25, 3)], 1350) == "INCOMPLETE"
    # c06u02 dev 29, nd:minimal at 1000 MHz: 6/20 at +0, 0/20 at +25 and +50; interval overlap had called it DEFECT
    assert margin_verdict([pt(0, 6), pt(25, 0), pt(50, 0)], 1350) == "MARGINAL"
    # the same chip, duty-cycle at 1000 MHz: 1/10 at +0, 0/10 twice: fewer failures, too few checks
    assert margin_verdict([pt(0, 1, 10), pt(25, 0, 10), pt(50, 0, 10)], 1350) == "INCONCLUSIVE"
    assert margin_verdict([pt(0, 2, 2), pt(50, 0, 2)], 1350) == "INCONCLUSIVE"


def test_classify_gtest():
    ok = {"testsuites": [{"testsuite": [{"name": "MaxUtilWorkload_AllDevices", "result": "COMPLETED"}]}]}
    assert classify_gtest(ok, "", 0).status == Status.PASS
    skip = {"testsuites": [{"testsuite": [{"name": "MaxUtilWorkload_AllDevices", "result": "SKIPPED"}]}]}
    assert classify_gtest(skip, "", 0).reason == "1 skipped: MaxUtilWorkload_AllDevices"
    bad = {"testsuites": [{"testsuite": [{"name": "X", "failures": [{"failure": "util 80.1% outside\nmore"}]}]}]}
    assert classify_gtest(bad, "", 1).reason == "X: util 80.1% outside"
    assert classify_gtest({"testsuites": []}, "", 0).reason == "no test matched the filter"
    # testdata/SOURCES.txt: k15u02 max-util, a C++ exception from an L1 ECC halt
    ecc = json.loads((TESTDATA / "gtest_l1_ecc_k15u02.json").read_text())
    assert classify_gtest(ecc, "", 1).reason == (
        "MaxUtilWorkload_AllDevices: TT_THROW: Chip 9 core 11-7: BRISC halted on an L1 double-bit error at bank 31 row 6"
    )
    assert classify_gtest(None, "", 139).status == Status.FAIL


def test_gtest_listed():
    listing = "Running main()\nMeshDispatchFixture.\n  MaxUtilWorkload_Smoke\n  MaxUtilWorkload_AllDevices\n"
    assert gtest_listed(listing, "MeshDispatchFixture.MaxUtilWorkload_AllDevices")
    assert not gtest_listed(listing, "MeshDispatchFixture.MaxUtilWorkload_Stress")


def test_nd_sweeps_each_nd_chip_alone_then_margin_on_failing_clocks(tmp_path):
    out = {
        "nd/minimal": "fail",  # ND on devices 19 and 26
        "nd/minimal_vf_sweep/sweep": {19: "sweep_nd1350", 26: "sweep_clean"},
        "nd/minimal_vf_sweep/margin": {19: "margin_marginal"},
    }
    rc, steps, shell = _run(tmp_path, ["nd:minimal"], outcomes=out)
    s = steps["nd:minimal"]
    assert rc == 1 and s["status"] == "FAIL"
    sw19, sw26 = s["fallbacks"]  # throttle_chip runs on HANG only
    assert (sw19["name"], sw19["target"]["dev"], sw19["verdict"], sw19["status"]) == (
        "vf_sweep",
        19,
        "MARGINAL",
        "FAIL",
    )
    assert sw19["margin"] == {"1350": "MARGINAL"} and sw19["margin_clocks"] == [800, 1350]
    assert (sw26["target"]["dev"], sw26["verdict"], sw26["status"]) == (26, "NOT_REPRODUCED", "WARN")
    assert {(p["pass"], p["mhz"], p["offset"], p["result"]) for p in sw19["points"]} >= {
        ("sweep", 1350, 0, "ND"),
        ("margin", 1350, 25, "ND"),
        ("margin", 1350, 50, "PASS"),
    }
    sweep = shell.chip_calls("nd/minimal_vf_sweep/sweep")
    assert sorted(c["env"]["TT_VISIBLE_DEVICES"] for c in sweep) == ["19", "26"]
    assert all(WEEKLY.steps[0].chip_id in c["cmd"] and "--didt-vf-sweep=800,1000,1200,1350" in c["cmd"] for c in sweep)
    assert all("--sweep-iterations=1000" in c["cmd"] and "--timeout" not in c["cmd"] for c in sweep)
    (margin,) = shell.chip_calls("nd/minimal_vf_sweep/margin")
    assert "--didt-vf-sweep=800,1350" in margin["cmd"] and "--enable-vdd-offsets" in margin["cmd"]
    # one galaxy reset before each parallel batch
    assert len(shell.reset_cmds("nd/minimal_vf_sweep/sweep")) == 1
    assert len(shell.reset_cmds("nd/minimal_vf_sweep/margin")) == 1


def test_margin_defect(tmp_path):
    out = {
        "nd/minimal": "fail",
        "nd/minimal_vf_sweep/sweep": {19: "sweep_nd1350", 26: "sweep_clean"},
        "nd/minimal_vf_sweep/margin": {19: "margin_defect"},
    }
    _, steps, _ = _run(tmp_path, ["nd:minimal"], outcomes=out)
    sw19 = steps["nd:minimal"]["fallbacks"][0]
    assert sw19["verdict"] == "DEFECT" and sw19["reason"].startswith("DEFECT: ND at [1350] MHz")


def test_hang_runs_throttle_chip_then_sweeps_its_nd(tmp_path):
    out = {
        "nd/minimal": "hang",  # triage names device 27
        "nd/minimal_throttle_chip": {27: "nd"},
        "nd/minimal_vf_sweep/sweep": {27: "sweep_nd1350"},
        "nd/minimal_vf_sweep/margin": {27: "margin_marginal"},
    }
    _, steps, shell = _run(tmp_path, ["nd:minimal"], outcomes=out)
    s = steps["nd:minimal"]
    assert s["status"] == "HANG"
    chip, sw = s["fallbacks"]
    assert (chip["name"], chip["status"], chip["reason"]) == (
        "throttle_chip",
        "FAIL",
        "ND alone at TT_MM_THROTTLE_PERF=5",
    )
    assert chip["target"]["dev"] == 27 and chip["trigger"] == "hang"
    (call,) = shell.chip_calls("nd/minimal_throttle_chip")
    assert call["env"]["TT_MM_THROTTLE_PERF"] == "5" and call["env"]["TT_VISIBLE_DEVICES"] == "27"
    assert "--didt-workload-iterations=2000" in call["cmd"]
    assert (sw["target"]["dev"], sw["trigger"], sw["verdict"]) == (27, "hang", "MARGINAL")


def test_throttle_chip_pass_and_hang(tmp_path):
    out = {"nd/minimal": "hang", "nd/minimal_throttle_chip": {27: "pass"}}
    _, steps, _ = _run(tmp_path, ["nd:minimal"], outcomes=out)
    chip, sw = steps["nd:minimal"]["fallbacks"]
    assert (chip["status"], chip["reason"]) == ("PASS", "passed alone at TT_MM_THROTTLE_PERF=5")
    assert (sw["name"], sw["status"]) == ("vf_sweep", "SKIP")


def test_sweep_hang_names_the_point(tmp_path):
    out = {"nd/minimal": "fail", "nd/minimal_vf_sweep/sweep": {19: "sweep_hung", 26: "sweep_clean"}}
    _, steps, _ = _run(tmp_path, ["nd:minimal"], outcomes=out)
    sw19 = steps["nd:minimal"]["fallbacks"][0]
    assert sw19["status"] == "HANG" and sw19["hung_at"] == {"mhz": 800, "offset": 0, "pass": "sweep"}
    assert sw19["reason"] == "hang in the sweep pass at 800 MHz VDD +0 mV"


def test_duty_chip_runs_without_the_galaxy_mgd(tmp_path):
    out = {"nd/duty-cycle-bursty-5": "hang", "nd/duty-cycle-bursty-5_throttle_chip": {27: "pass"}}
    _, _, shell = _run(tmp_path, ["nd:duty-cycle-bursty-5"], outcomes=out)
    first = shell.workload_calls("nd/duty-cycle-bursty-5")[0]["env"]
    (chip,) = shell.chip_calls("nd/duty-cycle-bursty-5_throttle_chip")
    assert "TT_MESH_GRAPH_DESC_PATH" in first and "TT_MESH_GRAPH_DESC_PATH" not in chip["env"]


def test_gtest_step_missing_binary_does_not_collect(tmp_path, monkeypatch):
    monkeypatch.setattr(steps_mod, "REPO", tmp_path / "repo")
    _, steps, _ = _run(tmp_path, ["maxutil:all-devices"])
    s = steps["maxutil:all-devices"]
    assert s["status"] == "FAIL" and "binary not built" in s["reason"]


def test_gtest_step_runs_binary_with_filter_and_json(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    binary = repo / "build/test/didt/unit_tests_didt_max_util"
    binary.parent.mkdir(parents=True)
    binary.write_text("")
    monkeypatch.setattr(steps_mod, "REPO", repo)

    class GtestShell(FakeShell):
        def __call__(self, cmd, log, env, cwd, timeout):
            if "--gtest_list_tests" in cmd:
                self.calls.append({"cmd": cmd, "log": log, "env": env, "timeout": timeout})
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_text("MeshDispatchFixture.\n  MaxUtilWorkload_AllDevices\n")
                return 0
            if "--gtest_output=json:" in cmd:
                self.calls.append({"cmd": cmd, "log": log, "env": env, "timeout": timeout})
                report = Path(re.search(r"--gtest_output=json:(\S+)", cmd)[1])
                util = "MAX_UTIL_FPU_UTILIZATION_PCT" in env
                res = {"name": "MaxUtilWorkload_AllDevices"}
                if not util:
                    res["failures"] = [{"failure": "Device 3 FPU utilization is outside the tolerance"}]
                report.write_text(json.dumps({"testsuites": [{"testsuite": [res]}]}))
                log.write_text("done\n")
                return 0 if util else 1
            return super().__call__(cmd, log, env, cwd, timeout)

    run_dir = tmp_path / "LOG_2026_11_29_04_00_host_abcdef12345"
    run_dir.mkdir()
    shell = GtestShell(run_dir)
    rc = run(WEEKLY, run_dir, CHIPS, {"maxutil:all-devices"}, set(), False, shell=shell, shell_all=shell.all)
    s = json.loads((run_dir / "status.json").read_text())["steps"][-1]
    assert rc == 1 and s["status"] == "FAIL"
    assert s["reason"] == "MaxUtilWorkload_AllDevices: Device 3 FPU utilization is outside the tolerance"
    (fb,) = s["fallbacks"]
    assert (fb["name"], fb["status"], fb["env"]) == ("util_throttle", "PASS", {"MAX_UTIL_FPU_UTILIZATION_PCT": "50"})
    first = next(c for c in shell.calls if "--gtest_output" in c["cmd"])
    assert "--gtest_filter=MeshDispatchFixture.MaxUtilWorkload_AllDevices" in first["cmd"]
    assert "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE" in first["env"]
