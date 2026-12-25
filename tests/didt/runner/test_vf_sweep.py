# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from tests.didt.runner import steps as steps_mod
from tests.didt.runner.checks import (
    TAIL_BYTES,
    Status,
    classify_gtest,
    gtest_listed,
    margin_verdict,
    sweep_last_step,
    sweep_points,
)
from tests.didt.runner.config import load
from tests.didt.runner.steps import run
from tests.didt.runner.chips import Chip
from tests.didt.runner.test_steps import CHIPS, TESTDATA, FakeShell

WEEKLY = load(Path(__file__).parents[1] / "runner_configs" / "weekly.json")
REAL = (TESTDATA / "vf_sweep_c10u08.txt").read_text()
LOG_LINE = "2026-11-29 03:03:02.048 | INFO     | tt_py_test_utils_common.op_test_base:{} - {}"
GALAXY_MINIMAL = next(s for s in WEEKLY.steps if s.key == "nd:minimal").ids[0]


def _where(dev: int) -> str:
    c = next(c for c in CHIPS if c.dev == dev)
    return f"UBB{c.tray} ASIC{c.asic} /dev/tenstorrent/{c.kmd} {c.bdf} board=0x47331831011"


def mesh_sweep_log(clocks, offsets, forced, nd=None, n=20, all_line=False, failed=True) -> str:
    """op_test_base's log of a full-mesh sweep: nd = {(dev, mhz, offset): k}. A line per forced device and point,
    or with all_line (every device forced) an "all 32 devices" line per point and device lines only where k > 0;
    then the ND summary of every device that failed anywhere."""
    nd = nd or {}
    steps = [(m, o) for m in clocks for o in offsets]
    lines = [
        LOG_LINE.format("_set_sweep_clock:564", f"VF sweep: step {i}/{len(steps)} (iterations {(i - 1) * 100}-): x")
        for i in range(1, len(steps) + 1)
    ]
    lines.append(LOG_LINE.format("_log_sweep_summary:839", "VF sweep summary. VCORE set = idle readback:"))
    for mhz, off in steps:
        if all_line:
            k_any = sum(1 for (d, m, o), k in nd.items() if (m, o) == (mhz, off) and k)
            lines.append(
                f"  AICLK {mhz:>5} MHz VDD +{off:>3} mV all 32 devices | {k_any} failing of {n} checks | "
                f"VCORE set 700-900 mV | during step: min VCORE 690 mV"
            )
        for dev in forced if not all_line else sorted({d for d, *_ in nd}):
            k = nd.get((dev, mhz, off), 0)
            if all_line and not k:
                continue
            lines.append(
                f"  AICLK {mhz:>5} MHz VDD +{off:>3} mV dev {dev} | ND {k}/{n} [0%-16%] | VCORE set {700 + off} mV | "
                f"during step VCORE {690 + off}/{695 + off}/{700 + off} mV, temp 30.0/40.0/50.0 C | 60 updates"
            )
    for dev in sorted({d for (d, _, _), k in nd.items() if k}):
        total = sum(k for (d, _, _), k in nd.items() if d == dev)
        lines.append(LOG_LINE.format("log_nd_core_summary:147", f"Chip map device {dev}: {_where(dev)}"))
        lines.append(
            LOG_LINE.format(
                "log_nd_core_summary:160",
                f"ND summary device {dev} [{_where(dev)}]: {total}/{n * len(steps)} checks; pattern single core (6,8); "
                f"failing checks per core: (6,8)x{total}",
            )
        )
    lines.append("=== 1 failed in 9.00s ===" if failed and nd else "=== 1 passed in 9.00s ===")
    return "\n".join(lines) + "\n"


def hung_sweep_log(clocks, steps_started: int) -> str:
    """A sweep killed by the hang hook: step lines up to the one that hung, no summary."""
    return (
        "\n".join(
            LOG_LINE.format("_set_sweep_clock:564", f"VF sweep: step {i}/{len(clocks)} (iterations x): x")
            for i in range(1, steps_started + 1)
        )
        + "\n"
    )


def step_result_log(mhz, offset, forced, nd=None, **kw) -> str:
    """What op_test_base logs when one step ends: the step's lines of the summary under their own header."""
    lines = mesh_sweep_log([mhz], (offset,), forced, nd, **kw).splitlines()
    return "\n".join(["VF sweep step result:", *(l for l in lines if l.startswith("  AICLK"))]) + "\n"


FREQS = [800, 1000, 1200, 1350]
SWEEP_ND1350 = (mesh_sweep_log(FREQS, (0,), [19, 26], {(19, 1350, 0): 12}), 1)


def _cfg(**sweep):
    cfg = copy.deepcopy(WEEKLY)
    for s in cfg.steps:
        s.fallbacks = [dataclasses.replace(f, **sweep) if f.kind == "vf_sweep" else f for f in s.fallbacks]
    return cfg


def _name(dev: int) -> str:
    return f"device {dev} ({CHIPS[dev].bdf})"


def _run(tmp_path, only, cfg=WEEKLY, snap=None, shell_class=None, **fake):
    run_dir = tmp_path / "LOG_2026_11_29_04_00_host_abcdef12345"
    run_dir.mkdir()
    shell = (shell_class or FakeShell)(run_dir, **fake)
    rc = run(cfg, run_dir, CHIPS, set(only), set(), False, shell=shell, snap=snap, shell_all=shell.all)
    doc = json.loads((run_dir / "status.json").read_text())
    return rc, {s["key"]: s for s in doc["steps"]}, shell


class GtestShell(FakeShell):
    """FakeShell plus the gtest binaries: the listing of the filter's test, and per attempt dir (log text, exit code)
    or (log text, exit code, JSON report or None). Without a report in the outcome, one from the exit code: 0 passes,
    1 fails with the log's "devices non-deterministic" line, any other code (a wedge exit, a kill) leaves none."""

    def __call__(self, cmd, log, env, cwd, timeout):
        test = re.search(r"--gtest_filter=(\S+)", cmd)
        if "--gtest_list_tests" in cmd:
            self.calls.append({"cmd": cmd, "log": log, "env": env, "timeout": timeout})
            log.parent.mkdir(parents=True, exist_ok=True)
            suite, name = test[1].split(".", 1)
            log.write_text(f"Running main() from gtest_main.cc\n{suite}.\n  {name}\n")
            return 0
        report = re.search(r"--gtest_output=json:(\S+)", cmd)
        if not report:
            return super().__call__(cmd, log, env, cwd, timeout)
        self.calls.append({"cmd": cmd, "log": log, "env": env, "timeout": timeout})
        log.parent.mkdir(parents=True, exist_ok=True)
        outcome = self.outcomes.get(str(log.parent.relative_to(self.run_dir)), ("", 0))
        text, rc = outcome[:2]
        name = test[1].split(".", 1)[1]
        if len(outcome) > 2:
            doc = outcome[2]
        elif rc == 0:
            doc = {"testsuites": [{"testsuite": [{"name": name, "result": "COMPLETED"}]}]}
        elif rc == 1:
            why = next((l for l in text.splitlines() if "devices non-deterministic" in l), "failed")
            doc = {"testsuites": [{"testsuite": [{"name": name, "failures": [{"failure": why}]}]}]}
        else:
            doc = None
        log.write_text(text)
        if doc is not None:
            Path(report[1]).write_text(json.dumps(doc))
        return rc


def _run_gtest_steps(tmp_path, monkeypatch, only, cfg=WEEKLY, **fake):
    """_run with every gtest binary of cfg built (empty files in a repo of its own) and GtestShell"""
    repo = tmp_path / "repo"
    for s in cfg.steps:
        for i in s.ids if s.runner == "gtest" else []:
            binary = repo / i.split("::", 1)[0]
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.write_text("")
    monkeypatch.setattr(steps_mod, "REPO", repo)
    return _run(tmp_path, only, cfg, shell_class=GtestShell, **fake)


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


def test_sweep_points_per_device_and_from_the_all_devices_line():
    text = mesh_sweep_log([800, 1350], (0,), [], {(19, 1350, 0): 4}, all_line=True)
    assert [(p["mhz"], p["k"], p["n"], "vcore" in p) for p in sweep_points(text, 19)] == [
        (800, 0, 20, False),
        (1350, 4, 20, True),
    ]
    assert [(p["mhz"], p["k"]) for p in sweep_points(text, 26)] == [(800, 0), (1350, 0)]
    text = mesh_sweep_log([800], (0, 25), [19, 26], {(26, 800, 25): 2})
    assert [(p["offset"], p["k"]) for p in sweep_points(text, 26)] == [(0, 0), (25, 2)]
    assert sweep_points(text, 3) == []


def _points(text, dev):
    return [(p["mhz"], p["offset"], p["k"], p["n"], p.get("vcore")) for p in sweep_points(text, dev)]


def test_step_results_without_a_summary_are_points():
    text = step_result_log(800, 0, [19, 26], {(19, 800, 0): 3}) + step_result_log(1000, 0, [19, 26])
    assert _points(text, 19) == [(800, 0, 3, 20, 700), (1000, 0, 0, 20, 700)]
    assert _points(text, 26) == [(800, 0, 0, 20, 700), (1000, 0, 0, 20, 700)]


@pytest.mark.parametrize("all_line", [False, True], ids=["line per device", "all-devices line"])
def test_a_point_in_a_step_result_and_the_summary_counts_once(all_line):
    nd = {(19, 1350, 0): 4, (26, 800, 25): 2}
    points = [(1350, 0), (1350, 25), (800, 0), (800, 25)]  # not in numeric order: the sweep's order is kept
    summary = mesh_sweep_log([1350, 800], (0, 25), [19, 26], nd, all_line=all_line)
    results = [
        step_result_log(m, o, [19, 26], {k: v for k, v in nd.items() if k[1:] == (m, o)}, all_line=all_line)
        for m, o in points
    ]
    for dev in (19, 26):
        want = _points(summary, dev)
        assert [(m, o, k) for m, o, k, *_ in want] == [(m, o, nd.get((dev, m, o), 0)) for m, o in points]
        assert _points("".join(results) + summary, dev) == want
        assert _points("".join(results), dev) == want
        assert _points("".join(results[2:]) + summary, dev) == want  # a log tail that starts mid-sweep


def test_nd_sweeps_failing_chips_on_the_full_mesh_then_margin(tmp_path):
    out = {
        "nd/minimal": "fail",  # ND on devices 19 and 26
        "nd/minimal_vf_sweep/sweep": SWEEP_ND1350,
        "nd/minimal_vf_sweep/margin": (
            mesh_sweep_log([800, 1350], (0, 25, 50), [19], {(19, 1350, 0): 20, (19, 1350, 25): 3}),
            1,
        ),
    }
    rc, steps, shell = _run(tmp_path, ["nd:minimal"], outcomes=out)
    s = steps["nd:minimal"]
    assert rc == 1 and s["status"] == "FAIL"
    sw19, sw26 = s["fallbacks"]  # throttle runs on HANG only
    assert (sw19["name"], sw19["target"]["dev"], sw19["verdict"], sw19["status"]) == (
        "vf_sweep",
        19,
        "MARGINAL",
        "FAIL",
    )
    assert sw19["margin"] == {"1350": "MARGINAL"} and sw19["margin_clocks"] == [800, 1350]
    assert (sw19["force"], sw19["forced"]) == ("failing", [19, 26])
    assert (sw26["target"]["dev"], sw26["verdict"], sw26["status"]) == (26, "NOT_REPRODUCED", "WARN")
    assert sw26["reason"] == "no ND at [800, 1000, 1200, 1350] MHz in the sweep"
    assert {(p["pass"], p["mhz"], p["offset"], p["result"]) for p in sw19["points"]} >= {
        ("sweep", 1350, 0, "ND"),
        ("margin", 1350, 25, "ND"),
        ("margin", 1350, 50, "PASS"),
    }
    # the step's own galaxy test, once per pass, forced on the failing chips only; no one-chip process
    (sweep,) = shell.workload_calls("nd/minimal_vf_sweep/sweep")
    assert GALAXY_MINIMAL in sweep["cmd"] and "TT_VISIBLE_DEVICES" not in sweep["env"]
    assert "--didt-vf-sweep=800,1000,1200,1350" in sweep["cmd"] and "--vf-sweep-devices=19,26" in sweep["cmd"]
    assert "--sweep-iterations=3000" in sweep["cmd"] and "--timeout" not in sweep["cmd"]
    assert "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE" in sweep["env"]
    (margin,) = shell.workload_calls("nd/minimal_vf_sweep/margin")
    assert "--didt-vf-sweep=800,1350" in margin["cmd"] and "--enable-vdd-offsets" in margin["cmd"]
    assert "--vf-sweep-devices=19" in margin["cmd"].split()
    assert not shell.chip_jobs
    assert len(shell.reset_cmds("nd/minimal_vf_sweep/sweep")) == 1
    assert len(shell.reset_cmds("nd/minimal_vf_sweep/margin")) == 1


def test_margin_defect(tmp_path):
    defect = {(19, 1350, 0): 20, (19, 1350, 25): 19, (19, 1350, 50): 18}
    out = {
        "nd/minimal": "fail",
        "nd/minimal_vf_sweep/sweep": SWEEP_ND1350,
        "nd/minimal_vf_sweep/margin": (mesh_sweep_log([800, 1350], (0, 25, 50), [19], defect), 1),
    }
    _, steps, _ = _run(tmp_path, ["nd:minimal"], outcomes=out)
    sw19 = steps["nd:minimal"]["fallbacks"][0]
    assert sw19["verdict"] == "DEFECT" and sw19["reason"].startswith("DEFECT: ND at [1350] MHz")


def test_force_all_forces_every_device_and_reads_the_all_devices_lines(tmp_path):
    out = {
        "nd/minimal": "fail",
        "nd/minimal_vf_sweep/sweep": (mesh_sweep_log(FREQS, (0,), [], {(19, 1350, 0): 5}, all_line=True), 1),
        "nd/minimal_vf_sweep/margin": (
            mesh_sweep_log([800, 1350], (0, 25, 50), [], {(19, 1350, 0): 5}, all_line=True),
            1,
        ),
    }
    _, steps, shell = _run(tmp_path, ["nd:minimal"], cfg=_cfg(force="all"), outcomes=out)
    sw19, sw26 = steps["nd:minimal"]["fallbacks"]
    assert sw19["forced"] == "all" and sw26["verdict"] == "NOT_REPRODUCED"
    assert sw19["verdict"] == "MARGINAL"  # 5/20 at +0, 0/40 at +25 and +50 mV
    for call in shell.workload_calls("nd/minimal_vf_sweep/sweep") + shell.workload_calls("nd/minimal_vf_sweep/margin"):
        assert "--vf-sweep-devices" not in call["cmd"]


def test_hang_runs_full_mesh_throttle_and_does_not_sweep_its_nd(tmp_path):
    # triage names device 27; the throttled full mesh shows ND on 19 and 26
    out = {"nd/minimal": "hang", "nd/minimal_throttle": "fail"}
    _, steps, shell = _run(tmp_path, ["nd:minimal"], outcomes=out)
    s = steps["nd:minimal"]
    assert s["status"] == "HANG"
    throttle, sw = s["fallbacks"]
    assert (throttle["name"], throttle["status"], throttle["env"]) == ("throttle", "FAIL", {"TT_MM_THROTTLE_PERF": "5"})
    assert [d["dev"] for d in throttle["devices"]] == [19, 26]
    (call,) = shell.workload_calls("nd/minimal_throttle")
    assert GALAXY_MINIMAL in call["cmd"] and call["env"]["TT_MM_THROTTLE_PERF"] == "5"
    assert (sw["name"], sw["status"]) == ("vf_sweep", "SKIP")
    assert sw["reason"] == "the first attempt hung; only ND without a hang is swept"
    assert not shell.workload_calls("nd/minimal_vf_sweep/sweep")


def test_throttle_pass_and_hang_persists(tmp_path):
    _, steps, _ = _run(tmp_path, ["nd:minimal"], outcomes={"nd/minimal": "hang", "nd/minimal_throttle": "pass"})
    throttle, sw = steps["nd:minimal"]["fallbacks"]
    assert (throttle["status"], sw["name"], sw["status"]) == ("PASS", "vf_sweep", "SKIP")
    assert sw["reason"] == "the first attempt hung; only ND without a hang is swept"
    (tmp_path / "b").mkdir()
    _, steps, _ = _run(tmp_path / "b", ["nd:minimal"], outcomes={"nd/minimal": "hang", "nd/minimal_throttle": "hang"})
    throttle, _ = steps["nd:minimal"]["fallbacks"]
    assert (throttle["status"], throttle["reason"]) == ("HANG", "hang persists at throttle 5")
    (tmp_path / "c").mkdir()
    nd = "2026-11-29 03:03:02.048 | WARNING  | x:_run_op_test:1 - Device 19 PCC: 0.98\n"
    _, steps, _ = _run(
        tmp_path / "c", ["nd:minimal"], outcomes={"nd/minimal": "hang", "nd/minimal_throttle": (nd, 137)}
    )
    throttle, _ = steps["nd:minimal"]["fallbacks"]
    assert throttle["reason"] == "hang persists at throttle 5; ND before the hang: device 19"


def test_margin_hang_on_another_chip_at_a_failing_clock(tmp_path):
    # ND on 26 at 1350 MHz; the margin pass hangs there at +25 or +50 mV and triage names 27
    first = (mesh_sweep_log([1350], (0,), [26], {(26, 1350, 0): 1}), 1)
    margin_steps = [(m, o) for m in (800, 1350) for o in (0, 25, 50)]
    for finished, verdict in ((4, "INCOMPLETE"), (5, "MARGINAL")):
        started = hung_sweep_log(margin_steps, finished + 1).splitlines(keepends=True)
        log = "".join(
            line + (step_result_log(m, o, [26], {(26, 1350, 0): 9}) if i < finished else "")
            for i, (line, (m, o)) in enumerate(zip(started, margin_steps))
        )
        out = {
            "nd/minimal": first,
            "nd/minimal_vf_sweep/sweep": (mesh_sweep_log(FREQS, (0,), [26], {(26, 1350, 0): 12}), 1),
            "nd/minimal_vf_sweep/margin": (log, 137),
        }
        d = tmp_path / verdict
        d.mkdir()
        _, steps, _ = _run(d, ["nd:minimal", "nd:lm-head"], outcomes=out)
        (sw,) = steps["nd:minimal"]["fallbacks"]
        assert (sw["status"], sw["verdict"], sw["margin"]) == ("FAIL", verdict, {"1350": verdict})
        assert sw["points"][-1]["result"] == "HANG"
        assert sw["reason"].endswith(f"hung at 1350 MHz VDD +{margin_steps[finished][1]} mV on {_name(27)}")
        assert steps["nd:lm-head"]["status"] == "PASS"


def test_sweep_hang_names_the_point_and_the_hung_device(tmp_path):
    # ND on 26 and 27; the sweep hangs at its second point and triage names 27
    first = (mesh_sweep_log([800], (0,), [26, 27], {(26, 800, 0): 1, (27, 800, 0): 2}), 1)
    out = {"nd/minimal": first, "nd/minimal_vf_sweep/sweep": (hung_sweep_log(FREQS, 2), 137)}
    _, steps, shell = _run(tmp_path, ["nd:minimal"], outcomes=out)
    sw26, sw27 = steps["nd:minimal"]["fallbacks"]
    hung_at = {"mhz": 1000, "offset": 0, "pass": "sweep", "devices": [27], "chips": [_name(27)]}
    assert sw27["status"] == "HANG" and sw27["hung_at"] == hung_at | {"this_chip": True}
    assert sw27["reason"] == f"hang in the sweep pass at 1000 MHz VDD +0 mV (triage: {_name(27)})"
    # 26 did not hang: no measured point, so no verdict, never HANG
    assert (sw26["status"], sw26["verdict"]) == ("FAIL", "NO_DATA") and sw26["hung_at"] == hung_at | {
        "this_chip": False
    }
    assert sw26["reason"].endswith(f"; the sweep pass hung at 1000 MHz VDD +0 mV on {_name(27)}")
    assert not shell.workload_calls("nd/minimal_vf_sweep/margin")


def test_sweep_hang_keeps_the_points_that_finished(tmp_path):
    # 26 and 27 swept; 800 MHz finished, 1000 MHz hung and triage names 27
    first = (mesh_sweep_log([800], (0,), [26, 27], {(26, 800, 0): 1, (27, 800, 0): 2}), 1)
    step1, step2 = hung_sweep_log(FREQS, 2).splitlines(keepends=True)
    debug = "x" * 127 + "\n"
    for nd26, debug_lines in ((0, 0), (5, 0), (5, TAIL_BYTES // 64)):  # the last: both steps start above the log tail
        result = step_result_log(800, 0, [26, 27], {(26, 800, 0): nd26, (27, 800, 0): 7})
        out = {
            "nd/minimal": first,
            "nd/minimal_vf_sweep/sweep": (step1 + result + step2 + debug * debug_lines, 137),
        }
        d = tmp_path / f"{nd26}-{debug_lines}"
        d.mkdir()
        _, steps, shell = _run(d, ["nd:minimal"], outcomes=out)
        sw26, sw27 = steps["nd:minimal"]["fallbacks"]
        assert (sw27["status"], sw27["verdict"]) == ("HANG", "HANG")
        assert [(p["mhz"], p["result"], p.get("k")) for p in sw27["points"]] == [(800, "ND", 7), (1000, "HANG", None)]
        assert sw27["reason"] == f"hang in the sweep pass at 1000 MHz VDD +0 mV (triage: {_name(27)}); ND at [800] MHz"
        # 26 did not hang: judged on 800 MHz, the only clock measured
        hung = f"; the sweep pass hung at 1000 MHz VDD +0 mV on {_name(27)}"
        if nd26:
            assert (sw26["status"], sw26["verdict"]) == ("FAIL", "INCOMPLETE")
        else:
            assert (sw26["status"], sw26["verdict"]) == ("WARN", "NOT_REPRODUCED")
            assert sw26["reason"] == f"no ND at [800] MHz in the sweep{hung}"
        assert sw26["reason"].endswith(hung)
        assert not shell.workload_calls("nd/minimal_vf_sweep/margin")


def test_sweep_timeout_after_a_finished_point_says_so(tmp_path):
    step1, step2 = hung_sweep_log(FREQS, 2).splitlines(keepends=True)
    log = step1 + step_result_log(800, 0, [19, 26]) + step2
    out = {"nd/minimal": "fail", "nd/minimal_vf_sweep/sweep": (log, steps_mod.TIMEOUT_RC)}
    _, steps, _ = _run(tmp_path, ["nd:minimal"], cfg=_cfg(budget_s=2700), outcomes=out)
    for sw in steps["nd:minimal"]["fallbacks"]:
        why = "timeout after 2700 s"
        assert (sw["verdict"], sw["no_summary"]) == ("NOT_REPRODUCED", {"sweep": why}) and "hung_at" not in sw
        assert sw["reason"] == f"no ND at [800] MHz in the sweep; no summary of the sweep pass ({why})"


def test_sweep_timeout_is_no_data_not_hang(tmp_path):
    out = {"nd/minimal": "fail", "nd/minimal_vf_sweep/sweep": "timeout"}
    _, steps, _ = _run(tmp_path, ["nd:minimal"], cfg=_cfg(budget_s=2700), outcomes=out)
    for sw in steps["nd:minimal"]["fallbacks"]:
        assert (sw["status"], sw["verdict"]) == ("FAIL", "NO_DATA") and "hung_at" not in sw
        # the pass timeout is cut to the budget left (2700 s of sweeping), below the fallback's 3600 s
        assert sw["reason"] == "no VF sweep summary in the log (timeout after 2700 s)"


def test_a_hang_another_chip_caused_keeps_this_chips_points(tmp_path):
    # triage names device 27 (not swept) in the margin pass: 19 keeps its sweep-pass ND, judged without margin data
    out = {
        "nd/minimal": "fail",
        "nd/minimal_vf_sweep/sweep": SWEEP_ND1350,
        "nd/minimal_vf_sweep/margin": (hung_sweep_log([800, 1350], 2), 137),
    }
    _, steps, _ = _run(tmp_path, ["nd:minimal"], outcomes=out)
    sw19 = steps["nd:minimal"]["fallbacks"][0]
    assert sw19["hung_at"]["devices"] == [27] and sw19["verdict"] == "INCOMPLETE" and sw19["status"] == "FAIL"
    assert sw19["reason"].endswith(f"; the margin pass hung at 800 MHz VDD +25 mV on {_name(27)}")


def test_a_chip_is_swept_once_per_run(tmp_path):
    out = {"nd/minimal": "fail", "nd/lm-head": "fail", "nd/minimal_vf_sweep/sweep": SWEEP_ND1350}
    _, steps, shell = _run(tmp_path, ["nd:minimal", "nd:lm-head"], outcomes=out)
    skipped = steps["nd:lm-head"]["fallbacks"]
    assert [(f["status"], f["target"]["dev"], f["swept_in"]) for f in skipped] == [
        ("SKIP", 19, "nd:minimal"),
        ("SKIP", 26, "nd:minimal"),
    ]
    assert skipped[0]["reason"] == f"{_name(19)} already swept in nd:minimal"
    assert not shell.workload_calls("nd/lm-head_vf_sweep/sweep")


def test_no_sweep_starts_once_the_budget_is_spent(tmp_path, monkeypatch):
    lm_head_nd = (mesh_sweep_log([800], (0,), [5], {(5, 800, 0): 1}), 1)  # ND on device 5 only
    out = {"nd/minimal": "fail", "nd/lm-head": lm_head_nd, "nd/minimal_vf_sweep/sweep": SWEEP_ND1350}
    monkeypatch.setattr(steps_mod, "MIN_SWEEP_PASS_S", 0)  # the sweep pass starts, then the budget is spent
    _, steps, shell = _run(tmp_path, ["nd:minimal", "nd:lm-head"], cfg=_cfg(budget_s=1e-9), outcomes=out)
    assert [f["status"] for f in steps["nd:minimal"]["fallbacks"]] != ["SKIP", "SKIP"]
    (skip,) = steps["nd:lm-head"]["fallbacks"]
    assert skip["status"] == "SKIP" and skip["budget"] and skip["reason"].startswith("sweep budget spent:")
    assert not shell.workload_calls("nd/lm-head_vf_sweep/sweep")
    # the budget is spent by the sweep pass: no margin pass starts, the chip has no margin verdict
    sw19 = steps["nd:minimal"]["fallbacks"][0]
    assert sw19["margin_skipped"] == "sweep budget spent (1e-09 s)" and sw19["verdict"] == "INCOMPLETE"
    assert sw19["reason"].endswith("; margin pass skipped: sweep budget spent (1e-09 s)")
    assert not shell.workload_calls("nd/minimal_vf_sweep/margin")


def test_targets_are_found_by_bdf_after_a_reset_renumbers(tmp_path):
    # the first attempt ran on all 32 chips; the sweep's reset leaves 0000:01:00.0 (dev 0) off the bus, so every
    # later dev moves down by one: 19 -> 18, 26 -> 25
    chips31 = [Chip(i, c.bdf, c.tray, c.asic, c.asic_id, c.kmd) for i, c in enumerate(CHIPS[1:])]
    snaps = iter([CHIPS])
    out = {
        "nd/minimal": "fail",
        "nd/minimal_vf_sweep/sweep": (mesh_sweep_log(FREQS, (0,), [18, 25], {(18, 1350, 0): 12}), 1),
    }
    _, steps, shell = _run(
        tmp_path, ["nd:minimal"], cfg=_cfg(margin=False), snap=lambda: next(snaps, chips31), outcomes=out
    )
    (sweep,) = shell.workload_calls("nd/minimal_vf_sweep/sweep")
    assert "--vf-sweep-devices=18,25" in sweep["cmd"]
    sw19, sw26 = steps["nd:minimal"]["fallbacks"]
    assert (sw19["target"]["dev"], sw19["target"]["bdf"], sw19["forced"]) == (19, CHIPS[19].bdf, [18, 25])
    assert (sw19["verdict"], sw26["verdict"]) == ("ND", "NOT_REPRODUCED")


def test_nd_only_in_a_throttled_rerun_is_not_swept(tmp_path):
    # throttle reruns on FAIL too here: 19 and 26 failed at full load, 5 only in the throttled rerun
    cfg = copy.deepcopy(WEEKLY)
    for s in cfg.steps:
        s.fallbacks = [dataclasses.replace(f, on=["HANG", "FAIL"]) if f.name == "throttle" else f for f in s.fallbacks]
    out = {
        "nd/minimal": "fail",
        "nd/minimal_throttle": (mesh_sweep_log([800], (0,), [5], {(5, 800, 0): 1}), 1),
        "nd/minimal_vf_sweep/sweep": SWEEP_ND1350,
    }
    _, steps, shell = _run(tmp_path, ["nd:minimal"], cfg=cfg, outcomes=out)
    (full,) = shell.workload_calls("nd/minimal_vf_sweep/sweep")
    assert "--vf-sweep-devices=19,26" in full["cmd"] and "TT_MM_THROTTLE_PERF" not in full["env"]
    sweeps = [f for f in steps["nd:minimal"]["fallbacks"] if f["name"] == "vf_sweep"]
    assert [(f["target"]["dev"], f["trigger"], f["env"]) for f in sweeps] == [(19, "nd", {}), (26, "nd", {})]


def test_sweep_keeps_the_mgd_and_drops_the_steps_timeout(tmp_path):
    cfg = _cfg(budget_s=2700)
    step = next(s for s in cfg.steps if s.key == "nd:minimal")
    step.env = {**step.env, "TT_MESH_GRAPH_DESC_PATH": "galaxy.textproto"}
    step.opts = [o for o in step.opts if not o.startswith("--timeout")] + ["--timeout", "1800"]
    out = {"nd/minimal": "fail", "nd/minimal_vf_sweep/sweep": SWEEP_ND1350}
    _, _, shell = _run(tmp_path, ["nd:minimal"], cfg=cfg, outcomes=out)
    (sweep,) = shell.workload_calls("nd/minimal_vf_sweep/sweep")
    assert "TT_MESH_GRAPH_DESC_PATH" in sweep["env"]
    # --timeout 1800 as two words: both are dropped; the wall timeout is the fallback's 3600 s, cut to the 2700 s budget
    assert "--timeout" not in sweep["cmd"] and " 1800" not in sweep["cmd"] and sweep["timeout"] == 2700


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
    (s,) = [s for s in json.loads((run_dir / "status.json").read_text())["steps"] if s["key"] == "maxutil:all-devices"]
    assert rc == 1 and s["status"] == "FAIL"
    assert s["reason"] == "MaxUtilWorkload_AllDevices: Device 3 FPU utilization is outside the tolerance"
    (fb,) = s["fallbacks"]
    assert (fb["name"], fb["status"], fb["env"]) == ("util_throttle", "PASS", {"MAX_UTIL_FPU_UTILIZATION_PCT": "50"})
    first = next(c for c in shell.calls if "--gtest_output" in c["cmd"])
    assert "--gtest_filter=MeshDispatchFixture.MaxUtilWorkload_AllDevices" in first["cmd"]
    assert "TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE" in first["env"]


MESH = (TESTDATA / "vf_sweep_mesh_c10u14.txt").read_text()


def test_sweep_points_from_real_mesh_log():
    # every device forced: an "all 32 devices" line per point, device lines only where a device had ND
    pt = lambda dev: [(p["mhz"], p["offset"], p.get("vcore"), p["k"], p["n"]) for p in sweep_points(MESH, dev)]
    assert pt(4) == [(800, 0, 715, 2, 2), (1350, 0, 814, 2, 2)]
    assert pt(1) == [(800, 0, 715, 2, 2), (1350, 0, None, 0, 2)]  # no ND at 1350: only the all-devices line
    assert sweep_last_step(MESH) == (2, 2)


def test_no_pass_starts_with_less_budget_left_than_a_pass_needs(tmp_path):
    out = {"nd/minimal": "fail", "nd/minimal_vf_sweep/sweep": SWEEP_ND1350}
    _, steps, shell = _run(tmp_path, ["nd:minimal"], cfg=_cfg(budget_s=steps_mod.MIN_SWEEP_PASS_S - 1), outcomes=out)
    fbs = steps["nd:minimal"]["fallbacks"]
    assert [(f["status"], f["budget"]) for f in fbs] == [("SKIP", True), ("SKIP", True)]
    assert f"under the {steps_mod.MIN_SWEEP_PASS_S} s a pass needs left" in fbs[0]["reason"]
    assert not shell.workload_calls("nd/minimal_vf_sweep/sweep")


def test_margin_reset_failure_keeps_sweep_points_and_says_so(tmp_path):
    out = {"nd/minimal": "fail", "nd/minimal_vf_sweep/sweep": SWEEP_ND1350}
    _, steps, shell = _run(tmp_path, ["nd:minimal"], outcomes=out, reset_fail={"nd/minimal_vf_sweep/margin"})
    sw19 = steps["nd:minimal"]["fallbacks"][0]
    assert sw19["margin_skipped"] == "reset failed before the margin pass; run aborted"
    assert sw19["verdict"] == "INCOMPLETE" and sw19["reason"].endswith(
        "; margin pass skipped: reset failed before the margin pass; run aborted"
    )
    assert not shell.workload_calls("nd/minimal_vf_sweep/margin")


def _cfg_from(cfg, **sweep):
    for s in cfg.steps:
        s.fallbacks = [dataclasses.replace(f, **sweep) if f.kind == "vf_sweep" else f for f in s.fallbacks]
    return cfg


def _chip_cfg():
    """weekly with the hang fallback of minimal as a chip-alone rerun (kind chip), the config Marko's first weekly
    shipped: the kind stays for manual configs."""
    cfg = copy.deepcopy(WEEKLY)
    (s,) = [s for s in cfg.steps if s.key == "nd:minimal"]
    s.chip_id = "tests/didt/test_minimal_matmul.py::test_minimal_matmul[blackhole-bf16_HiFi2-1chips]"
    s.fallbacks = [
        dataclasses.replace(f, name="throttle_chip", kind="chip") if f.name == "throttle" else f for f in s.fallbacks
    ]
    return _cfg_from(cfg, margin=False)


def test_chip_rerun_of_a_hung_chip_is_not_swept(tmp_path):
    out = {"nd/minimal": "hang", "nd/minimal_throttle_chip": {27: "nd"}}  # triage names device 27
    _, steps, shell = _run(tmp_path, ["nd:minimal"], cfg=_chip_cfg(), outcomes=out)
    chip, sw = steps["nd:minimal"]["fallbacks"]
    assert (chip["name"], chip["status"], chip["reason"]) == (
        "throttle_chip",
        "FAIL",
        "ND alone at TT_MM_THROTTLE_PERF=5",
    )
    (call,) = shell.chip_calls("nd/minimal_throttle_chip")
    assert call["env"]["TT_MM_THROTTLE_PERF"] == "5" and call["env"]["TT_VISIBLE_DEVICES"] == "27"
    assert (sw["name"], sw["status"]) == ("vf_sweep", "SKIP")
    assert not shell.workload_calls("nd/minimal_vf_sweep/sweep")


def test_chip_rerun_pass_leaves_nothing_to_sweep(tmp_path):
    out = {"nd/minimal": "hang", "nd/minimal_throttle_chip": {27: "pass"}}
    _, steps, _ = _run(tmp_path, ["nd:minimal"], cfg=_chip_cfg(), outcomes=out)
    chip, sw = steps["nd:minimal"]["fallbacks"]
    assert (chip["status"], chip["reason"]) == ("PASS", "passed alone at TT_MM_THROTTLE_PERF=5")
    assert (sw["name"], sw["status"]) == ("vf_sweep", "SKIP")
