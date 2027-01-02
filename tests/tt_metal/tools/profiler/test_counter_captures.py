# SPDX-FileCopyrightText: © 2027 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Offline tests for the RISC-V PMC, NoC interface and router counter options of python -m tracy. No hardware."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import tracy.__main__ as tracy_cli

PMC = "--profiler-capture-riscv-pmc"
PMC_DM = "--profiler-capture-riscv-pmc-dm"
NOC = "--profiler-capture-noc-counters"
ROUTER = "--profiler-capture-router-counters"
CAPTURE_ENV_VARS = (
    "TT_METAL_PROFILE_RISCV_PMC",
    "TT_METAL_PROFILE_RISCV_PMC_DM",
    "TT_METAL_PROFILE_NOC_COUNTERS",
    "TT_METAL_PROFILE_ROUTER_COUNTERS",
)


class WorkloadReached(Exception):
    pass


@pytest.fixture
def run_tracy(monkeypatch, tmp_path):
    """Run main() up to the point where it would start the capture tool and the workload."""
    saved = dict(os.environ)
    for env_var in (*CAPTURE_ENV_VARS, "TT_METAL_TRACE_PROFILER", "TT_METAL_STREAMING_PROFILER"):
        os.environ.pop(env_var, None)

    def reached(*args, **kwargs):
        raise WorkloadReached

    monkeypatch.setattr(tracy_cli, "run_report_setup", reached)
    monkeypatch.setattr(subprocess, "Popen", reached)

    def run(arch, *args, env=()):
        os.environ.update({"ARCH_NAME": arch, **dict(env)})
        for env_var in ("TT_METAL_DEVICE_ARCH", "TT_ARCH_NAME"):
            os.environ.pop(env_var, None)
        monkeypatch.setattr(sys, "argv", ["tracy", "-r", "-o", str(tmp_path), *args, "workload.py"])
        with pytest.raises(WorkloadReached):  # allow-pytest.raises
            tracy_cli.main()
        return {v: os.environ[v] for v in CAPTURE_ENV_VARS if v in os.environ}

    yield run
    os.environ.clear()
    os.environ.update(saved)


@pytest.mark.parametrize(
    "arch, args, expected",
    [
        ("blackhole", [f"{PMC}=0x10110111,0xA0000000"], {"TT_METAL_PROFILE_RISCV_PMC": "0x10110111,0xA0000000"}),
        ("blackhole", [f"{PMC}=0x80000"], {"TT_METAL_PROFILE_RISCV_PMC": "0x80000"}),
        (
            "quasar",
            [f"{PMC}=0x80000", f"{PMC_DM}=0x201,0x801,0x202,0x402"],
            {"TT_METAL_PROFILE_RISCV_PMC": "0x80000", "TT_METAL_PROFILE_RISCV_PMC_DM": "0x201,0x801,0x202,0x402"},
        ),
        ("wormhole_b0", [f"{NOC}=on"], {"TT_METAL_PROFILE_NOC_COUNTERS": "on"}),
        ("quasar", [f"{NOC}=7"], {"TT_METAL_PROFILE_NOC_COUNTERS": "7"}),
        ("blackhole", [f"{ROUTER}=on"], {"TT_METAL_PROFILE_ROUTER_COUNTERS": "on"}),
        # 2 NoCs x 2 ports x 8 channels kept apart: exactly the 32 values that fit
        ("blackhole", [f"{ROUTER}=0x10300FF"], {"TT_METAL_PROFILE_ROUTER_COUNTERS": "0x10300FF"}),
    ],
)
def test_option_reaches_the_workload(run_tracy, arch, args, expected):
    assert run_tracy(arch, *args) == expected


@pytest.mark.parametrize(
    "arch, args, message",
    [
        ("wormhole_b0", [f"{PMC}=0x80000"], f"{PMC} is only supported on Blackhole and Quasar"),
        ("wormhole_b0", [f"{ROUTER}=on"], f"{ROUTER} is only supported on Blackhole and Quasar"),
        ("blackhole", [f"{PMC}=0x80000", f"{PMC_DM}=0x201"], f"{PMC_DM} is only supported on Quasar"),
        ("quasar", [f"{PMC_DM}=0x201"], f"{PMC_DM} needs {PMC}"),
        ("blackhole", [f"{PMC}=0,0"], f"{PMC}=0,0 selects no event"),
        ("blackhole", [f"{PMC}=0x1,1"], f"{PMC}=0x1,1 gives two counters the same event select"),
        ("blackhole", [f"{PMC}=1,2,3"], f"{PMC}=1,2,3: expected one to 2"),
        ("blackhole", [f"{PMC}=0x100000000"], f"{PMC}=0x100000000: expected one to 2"),
        ("wormhole_b0", [f"{NOC}=8"], f"{NOC}=8: expected on or a mask"),
        ("wormhole_b0", [f"{NOC}=0"], f"{NOC}=0: expected on or a mask"),
        ("blackhole", [f"{ROUTER}=0x2"], f"{ROUTER}=0x2 needs at least one virtual channel"),
        ("blackhole", [f"{ROUTER}=0x40001"], f"{ROUTER}=0x40001 selects no port"),
        (
            "blackhole",
            [f"{ROUTER}=0x10301FF"],
            f"{ROUTER}=0x10301FF captures 36 values per launch on blackhole, at most 32",
        ),
        ("quasar", [f"{ROUTER}=0x1FF001F"], f"{ROUTER}=0x1FF001F captures 40 values per launch on quasar, at most 32"),
        *[
            ("quasar", [option, "--device-trace-profiler"], f"{name} cannot be combined with --device-trace-profiler")
            for name, option in ((PMC, f"{PMC}=0x80000"), (NOC, f"{NOC}=on"), (ROUTER, f"{ROUTER}=on"))
        ],
    ],
)
def test_option_that_cannot_apply_stops_before_the_workload(run_tracy, capsys, arch, args, message):
    with pytest.raises(SystemExit) as stop:  # allow-pytest.raises
        run_tracy(arch, *args)
    assert stop.value.code == 2
    assert message in " ".join(capsys.readouterr().err.split())


def test_matching_variable_does_not_skip_the_checks(run_tracy, capsys):
    """A direct --no-capture-tool run is checked as well, also when the variable already holds the option's value."""
    with pytest.raises(SystemExit) as stop:  # allow-pytest.raises
        run_tracy("wormhole_b0", "--no-capture-tool", f"{NOC}=0", env={"TT_METAL_PROFILE_NOC_COUNTERS": "0"})
    assert stop.value.code == 2
    assert f"{NOC}=0: expected on or a mask" in " ".join(capsys.readouterr().err.split())


@pytest.mark.parametrize("env_var", ["TT_METAL_STREAMING_PROFILER", "TT_METAL_TRACE_PROFILER"])
def test_profiler_chosen_by_environment_is_refused_too(run_tracy, capsys, env_var):
    with pytest.raises(SystemExit):  # allow-pytest.raises
        run_tracy("wormhole_b0", f"{NOC}=on", env={env_var: "1"})
    assert f"{NOC} cannot be combined with {env_var}" in capsys.readouterr().err
    assert run_tracy("wormhole_b0", f"{NOC}=on", env={env_var: "0"}) == {"TT_METAL_PROFILE_NOC_COUNTERS": "on"}


def test_variables_without_their_option_are_ignored(run_tracy):
    """The same as TT_METAL_PROFILE_PERF_COUNTERS: only the options select counters."""
    env = {v: "1" for v in (*CAPTURE_ENV_VARS, "TT_METAL_PROFILE_PERF_COUNTERS")}
    assert run_tracy("wormhole_b0", f"{NOC}=4", env=env) == {"TT_METAL_PROFILE_NOC_COUNTERS": "4"}
    assert "TT_METAL_PROFILE_PERF_COUNTERS" not in os.environ


def test_help_names_each_option_with_its_architectures(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["tracy", "--help"])
    with pytest.raises(SystemExit):  # allow-pytest.raises
        tracy_cli.main()
    text = " ".join(capsys.readouterr().out.split())
    for option, limit in (
        (PMC, "One event pair per run. Blackhole and Quasar only"),
        (PMC_DM, "Quasar only"),
        (NOC, "Wormhole, Blackhole and Quasar"),
        (ROUTER, "At most 32 values per launch. Blackhole and Quasar only"),
    ):
        assert option in text and limit in text
