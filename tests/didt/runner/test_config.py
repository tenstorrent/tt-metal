# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tests.didt.runner.config import ConfigError, load, opt_value

CONFIGS = Path(__file__).parents[1] / "runner_configs"
WEEKLY = CONFIGS / "weekly.json"

STEP = {
    "key": "nd:x",
    "runner": "pytest",
    "ids": ["tests/didt/x.py::t[p]"],
    "opts": ["--timeout=0"],
    "env": {},
    "timeout": None,
    "check": "nd_report",
    "fallbacks": ["throttle"],
    "note": "",
}
BASE = {
    "version": 1,
    "hang_secs": 120,
    "reset": {"cmd": "tt-smi -glx_reset_auto", "tries": 3, "timeout": 600},
    "smi": {"cmd": "tt-smi -s --snapshot_no_tty", "timeout": 120},
    "collect": {"cmd": "pytest --collect-only -q -p no:benchmark", "timeout": 600},
    "fallbacks": {"throttle": {"env": {"TT_MM_THROTTLE_PERF": "5"}, "opts": []}},
    "steps": [STEP],
}


def _load_errors(path) -> list[str]:
    # The repo's expect_error fixture lives in a conftest; these tests run with --noconftest.
    try:
        load(path)
    except ConfigError as e:
        return e.errors
    pytest.fail(f"{path} loaded without a ConfigError")


def _errors(tmp_path, cfg) -> list[str]:
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    return _load_errors(path)


def _with_step(**changes):
    cfg = copy.deepcopy(BASE)
    cfg["steps"][0].update(changes)
    return cfg


def test_every_shipped_tier_loads():
    assert sorted(p.stem for p in CONFIGS.glob("*.json")) == ["daily", "install", "weekly"]
    for path in CONFIGS.glob("*.json"):
        load(path)


def test_daily_is_minimal_matmul_with_its_fallbacks():
    weekly = {s.key: s for s in load(WEEKLY).steps}
    daily = load(CONFIGS / "daily.json")
    assert [s.key for s in daily.steps] == ["nd:minimal"]
    s = daily.steps[0]
    assert [f.name for f in s.fallbacks] == ["throttle", "pin_core"]
    assert (s.ids, s.opts, s.env) == (weekly["nd:minimal"].ids, weekly["nd:minimal"].opts, weekly["nd:minimal"].env)
    assert s.pin_id == (
        "tests/didt/test_minimal_matmul.py::test_specific_chip_minimal_matmul[blackhole-bf16_HiFi2-galaxy-galaxy_chip_0]"
    )
    assert daily.steps[0].fallbacks[0].on == ("FAIL", "HANG")
    assert daily.steps[0].fallbacks[1].hang_reset == {"cmd": "tt-smi -r", "timeout": 600}
    assert daily.hang_secs == load(WEEKLY).hang_secs


# The original single-VC screens, then the full transaction-type matrix of #66133 (the burst-1 unicast steps). The
# Ethernet-source cases run in the C++ test (tests/didt/noc_eth), the others in test_noc_integrity.py.
NOC_GTEST = {
    "from_eth_unicast_burst8": "UnicastBurst8",
    "from_eth_unicast_burst1": "UnicastBurst1",
    "from_eth_multicast": "Multicast",
}
NOC_INTEGRITY_CASES = {
    "nd:noc-from-eth-unicast-burst8": "from_eth_unicast_burst8",
    "nd:noc-from-tensix-unicast-burst8": "from_tensix_unicast_burst8",
    "nd:noc-from-eth-unicast-burst1": "from_eth_unicast_burst1",
    "nd:noc-from-tensix-unicast-burst1": "from_tensix_unicast_burst1",
    "nd:noc-from-tensix-multicast": "from_tensix_multicast",
    "nd:noc-from-eth-multicast": "from_eth_multicast",
    "nd:noc-from-host-multicast": "from_host_multicast",
}
NOC_INTEGRITY_KEYS = list(NOC_INTEGRITY_CASES)


def test_install_is_weekly():
    """The deployment suite runs what the weekly health check runs."""
    assert (CONFIGS / "install.json").read_bytes() == WEEKLY.read_bytes()


def test_install_noc_integrity_steps():
    for config in (WEEKLY, CONFIGS / "install.json"):
        steps = load(config).steps
        # last, so a NOC hang (slow dispatch, not swept here) cannot cost the DIDT screens their time
        n = len(NOC_INTEGRITY_KEYS)
        assert [s.key for s in steps[-n:]] == NOC_INTEGRITY_KEYS
        for s in steps[-n:]:
            src = NOC_INTEGRITY_CASES[s.key]
            cpp = src in NOC_GTEST
            if cpp:  # the C++ test opens the whole system mesh, as the galaxy id does
                assert s.ids == [f"build/test/didt/unit_tests_didt_noc_eth::NocFromEth.{NOC_GTEST[src]}"]
            else:
                assert s.ids == [f"tests/didt/test_noc_integrity.py::test_noc_integrity[blackhole-galaxy-{src}]"]
            runner = "gtest" if cpp else "pytest"
            assert (s.runner, s.check, s.env) == (runner, "nd_report", {"TT_METAL_SLOW_DISPATCH_MODE": "1"})
            # the vf_sweep fallback sweeps at the step's own iterations: a multiple of the check interval
            assert "--didt-workload-iterations=20" in s.opts and "--determinism-check-interval=5" in s.opts
            # the sweep first, so it sweeps the screen's own load; then the diagnostic reruns, after a FAIL only: all 16
            # transaction types where the case runs one, and every Tensix core as a source to every destination (a
            # Tensix rerun, so not for the C++ Ethernet steps). The multicast cases run all their types from every
            # sender already: the sweep only
            one_type, mcast = src.endswith("_burst8"), src.endswith("_multicast")
            every_tensix = not mcast and not cpp
            assert [(f.name, f.kind) for f in s.fallbacks] == [("vf_sweep", "vf_sweep")] + (
                [("noc_all_txns", "env")] if one_type else []
            ) + ([("noc_every_tensix", "env")] if every_tensix else [])
            diagnostics = {f.name: (f.env, f.opts, f.on) for f in s.fallbacks[1:]}
            # every Tensix core to every destination takes about 9 min per step at 20 passes on a galaxy: 5 passes
            every = ({"NOC_TEST_EVERY_TENSIX": "1"}, ["--didt-workload-iterations=5"], ("FAIL",))
            assert not every_tensix or diagnostics["noc_every_tensix"] == every
            if one_type:
                assert diagnostics["noc_all_txns"] == ({"NOC_TEST_TXN_MASK": "0xffff"}, [], ("FAIL",))
            # the sweep reruns this full-mesh id and forces AICLK/VDD only on the failing chips
            assert not s.pin_id and not s.chip_id
            assert s.fallbacks[0].force == "failing"


def test_weekly_steps_and_fallbacks():
    c = load(WEEKLY)
    keys = [s.key for s in c.steps]
    assert keys == [
        "nd:minimal",
        "nd:ff1",
        "nd:lm-head",
        "nd:duty-cycle-bursty-5",
        "nd:sdxl-conv-unet-resnet-2560x1280",
        "nd:sdxl-conv-vae-upsample-512",
        "nd:mcast-ack",
        "maxutil:all-devices",
        "nd:mla-soak",
        *NOC_INTEGRITY_KEYS,
    ]
    for s in c.steps:
        if s.check == "nd_report" and s.runner == "pytest" and s.key not in NOC_INTEGRITY_KEYS:
            assert ("galaxy" in s.ids[0] or "-all]" in s.ids[0]) and not s.pin_id and not s.chip_id
            assert [(f.name, f.kind) for f in s.fallbacks] == [("throttle", "env"), ("vf_sweep", "vf_sweep")]
    throttle, sweep = c.steps[0].fallbacks
    assert throttle.env == {"TT_MM_THROTTLE_PERF": "5"} and throttle.on == ("HANG",)
    assert sweep.freqs == (800, 1000, 1200, 1350) and sweep.margin and sweep.sweep_iterations is None
    assert (sweep.force, sweep.budget_s, sweep.timeout) == ("failing", 2700, 3600)
    assert c.steps[3].env == {
        "TT_MESH_GRAPH_DESC_PATH": "tt_metal/fabric/mesh_graph_descriptors/single_bh_galaxy_mesh_graph_descriptor.textproto"
    }
    by_key = {s.key: s for s in c.steps}
    ack = by_key["nd:mcast-ack"]
    assert (ack.runner, ack.env, ack.timeout) == ("each_chip", {"MATMUL_ITERS": "10"}, 1800)
    (fb,) = ack.fallbacks
    assert (fb.name, fb.kind, fb.on) == ("throttle_hang", "env", ("HANG",))
    assert fb.env == {"TT_MM_THROTTLE_PERF": "5", "MATMUL_ITERS": "100"}
    mu = by_key["maxutil:all-devices"]
    assert (mu.runner, mu.check, [f.name for f in mu.fallbacks]) == ("gtest", "gtest", ["util_throttle"])
    assert mu.ids == ["build/test/didt/unit_tests_didt_max_util::MeshDispatchFixture.MaxUtilWorkload_AllDevices"]
    assert mu.fallbacks[0].env == {"MAX_UTIL_FPU_UTILIZATION_PCT": "50"}
    mla = by_key["nd:mla-soak"]
    assert (mla.runner, mla.check, mla.fallbacks, mla.timeout) == ("pytest", "mla_determinism", [], 3600)
    assert mla.ids == [
        "models/demos/deepseek_v3_d_p/tests/test_mla.py::test_mla_chunked_prefill"
        "[blackhole-sp_only-with_determinism-scalar-k3-deep-200k+5k-func-torus-xy-8x4]"
    ]
    assert opt_value(mla.opts, "--mla-determinism-reps") == "2500"
    assert "--mla-nd-localize" in mla.opts


def _sweep_cfg(**fb):
    cfg = copy.deepcopy(BASE)
    sweep = {"kind": "vf_sweep", "freqs": [800, 1350], "sweep_iterations": None, "margin": True, "timeout": 60}
    cfg["fallbacks"]["vf_sweep"] = {**sweep, **fb}
    cfg["steps"][0]["fallbacks"] = ["throttle", "vf_sweep"]
    return cfg


@pytest.mark.parametrize("tier", ["daily", "install", "weekly"])
def test_every_swept_step_checks_determinism(tier):
    # A sweep reruns the step's own opts with --sweep-iterations=<fallback's, else the step's iterations, else 1000>
    # (steps.py), and OpTestBase refuses a sweep without determinism checks or whose iterations are not a multiple of
    # the check interval: either would only show up on hardware, after the first attempt failed.
    for step in load(CONFIGS / f"{tier}.json").steps:
        for fb in (f for f in step.fallbacks if f.kind == "vf_sweep"):
            interval = opt_value(step.opts, "--determinism-check-interval")
            assert interval is not None and int(interval) > 0, step.key
            iterations = fb.sweep_iterations or int(opt_value(step.opts, "--didt-workload-iterations") or 1000)
            assert iterations % int(interval) == 0, step.key


def test_opt_reads_both_spellings():
    assert opt_value(["--timeout", "1800", "--x=1"], "--timeout") == "1800"
    assert opt_value(["--x=1", "--x=2"], "--x") == "2"
    assert opt_value(["--y=1"], "--x") is None


def test_vf_sweep_force_and_budget_load(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_sweep_cfg(force="all", budget_s=600)))
    fb = load(path).steps[0].fallbacks[1]
    assert (fb.force, fb.budget_s) == ("all", 600)
    path.write_text(json.dumps(_sweep_cfg()))
    fb = load(path).steps[0].fallbacks[1]
    assert (fb.force, fb.budget_s) == ("failing", None)


def test_vf_sweep_bad_force_and_budget(tmp_path):
    errors = _errors(tmp_path, _sweep_cfg(force="one", budget_s=0))
    assert "fallback vf_sweep: force must be one of failing, all" in errors
    assert "fallback vf_sweep: budget_s must be seconds > 0 or null" in errors


def test_vf_sweep_needs_a_full_mesh_step(tmp_path):
    cfg = _sweep_cfg()
    cfg["steps"][0] |= {"runner": "each_chip", "fallbacks": ["vf_sweep"]}
    assert "nd:x: fallback 'vf_sweep' (vf_sweep) reruns the step's full-mesh ids; not for 'each_chip'" in _errors(
        tmp_path, cfg
    )


def test_vf_sweep_on_a_gtest_step_loads(tmp_path):
    cfg = _sweep_cfg()
    cfg["steps"][0] |= {
        "runner": "gtest",
        "ids": ["build/test/didt/unit_tests_didt_noc_eth::NocFromEth.UnicastBurst8"],
        "opts": [],
    }
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    assert [f.kind for f in load(path).steps[0].fallbacks] == ["env", "vf_sweep"]


def test_vf_sweep_needs_one_id(tmp_path):
    cfg = _sweep_cfg()
    cfg["steps"][0]["ids"] = ["tests/didt/x.py::t[p]", "tests/didt/x.py::t[q]"]
    assert "nd:x: fallback 'vf_sweep' (vf_sweep) needs exactly one id: one sweep summary per run" in _errors(
        tmp_path, cfg
    )


def test_config_identity(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(BASE))
    c = load(path)
    assert c.path == path and c.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert c.hang_secs == 120 and c.reset["tries"] == 3 and c.collect["cmd"].startswith("pytest --collect-only")


def test_unknown_field(tmp_path):
    assert any("nd:x: unknown field 'iters'" in e for e in _errors(tmp_path, _with_step(iters=5)))


def test_unknown_top_level_field(tmp_path):
    assert any("unknown field 'hang_sec'" in e for e in _errors(tmp_path, {**BASE, "hang_sec": 5}))


def test_missing_field(tmp_path):
    cfg = copy.deepcopy(BASE)
    del cfg["steps"][0]["check"]
    assert any("nd:x: missing field 'check'" in e for e in _errors(tmp_path, cfg))


def test_duplicate_key(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["steps"].append(copy.deepcopy(STEP))
    assert any("duplicate key 'nd:x'" in e for e in _errors(tmp_path, cfg))


def test_unknown_check(tmp_path):
    assert any("unknown check 'nd'" in e for e in _errors(tmp_path, _with_step(check="nd")))


def test_unknown_runner(tmp_path):
    assert any("unknown runner 'bash'" in e for e in _errors(tmp_path, _with_step(runner="bash")))


def test_unknown_fallback(tmp_path):
    assert any("unknown fallback 'core_cap'" in e for e in _errors(tmp_path, _with_step(fallbacks=["core_cap"])))


def test_k_in_opts(tmp_path):
    assert any("'-k' in opts" in e for e in _errors(tmp_path, _with_step(opts=["-k", "galaxy"])))


def test_m_in_opts(tmp_path):
    assert any("'-m' in opts" in e for e in _errors(tmp_path, _with_step(opts=["-m=slow"])))


def test_id_without_colons(tmp_path):
    assert any("id without '::'" in e for e in _errors(tmp_path, _with_step(ids=["tests/didt/x.py"])))


def test_non_string_env_value(tmp_path):
    assert any("env 'N' must be a string" in e for e in _errors(tmp_path, _with_step(env={"N": 10})))


def test_non_string_fallback_env_value(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["fallbacks"]["throttle"]["env"]["TT_MM_THROTTLE_PERF"] = 5
    assert any("env 'TT_MM_THROTTLE_PERF' must be a string" in e for e in _errors(tmp_path, cfg))


def test_each_chip_step_loads(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_with_step(runner="each_chip")))
    assert load(path).steps[0].runner == "each_chip"


def test_each_chip_with_pin_id(tmp_path):
    errors = _errors(tmp_path, _with_step(runner="each_chip", pin_id="tests/didt/x.py::t_chip[p]"))
    assert any("'pin_id' is for the pytest runner" in e for e in errors)


def test_each_chip_needs_nd_report(tmp_path):
    errors = _errors(tmp_path, _with_step(runner="each_chip", check="run_to_run"))
    assert any("each_chip runner needs check 'nd_report'" in e for e in errors)


def test_gtest_step_with_nd_report_loads(tmp_path):
    path = tmp_path / "c.json"
    step = {"runner": "gtest", "ids": ["build/test/didt/unit_tests_didt_noc_eth::NocFromEth.UnicastBurst8"], "opts": []}
    path.write_text(json.dumps(_with_step(**step)))
    s = load(path).steps[0]
    assert (s.runner, s.check) == ("gtest", "nd_report")


def test_gtest_step_needs_gtest_or_nd_report(tmp_path):
    step = {"runner": "gtest", "ids": ["build/test/didt/x::S.T"], "check": "run_to_run"}
    assert "nd:x: gtest runner needs check 'gtest' or 'nd_report'" in _errors(tmp_path, _with_step(**step))


def test_cmd_is_not_a_step_field(tmp_path):
    assert any("nd:x: unknown field 'cmd'" in e for e in _errors(tmp_path, _with_step(cmd="python x.py")))


def test_all_errors_reported_together(tmp_path):
    assert len(_errors(tmp_path, _with_step(check="nd", runner="bash"))) == 2


def test_bad_json(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("{")
    assert len(_load_errors(path)) == 1


def test_unknown_field_in_reset(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["reset"]["retries"] = 3
    assert any("reset: unknown field 'retries'" in e for e in _errors(tmp_path, cfg))


PIN = {"kind": "pin_core", "hang_reset": {"cmd": "tt-smi -r", "timeout": 600}}


def test_pin_core_fallback_loads(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["fallbacks"]["pin_core"] = PIN
    cfg["steps"][0].update(fallbacks=["throttle", "pin_core"], pin_id="tests/didt/x.py::t_chip[p]")
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    step = load(path).steps[0]
    assert step.pin_id == "tests/didt/x.py::t_chip[p]"
    assert [(f.name, f.kind) for f in step.fallbacks] == [("throttle", "env"), ("pin_core", "pin_core")]


def test_unknown_fallback_kind(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["fallbacks"]["pin"] = {"kind": "per_core"}
    assert any("fallback pin: unknown kind 'per_core'" in e for e in _errors(tmp_path, cfg))


def test_pin_core_fallback_fields(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["fallbacks"]["pin_core"] = {**PIN, "env": {}, "max_devices": 2}
    errors = _errors(tmp_path, cfg)
    assert any("fallback pin_core: unknown field 'env'" in e for e in errors)
    assert any("fallback pin_core: unknown field 'max_devices'" in e for e in errors)


def test_each_chip_with_pin_core(tmp_path):
    cfg = _with_step(runner="each_chip", fallbacks=["throttle", "pin_core"])
    cfg["fallbacks"]["pin_core"] = PIN
    errors = _errors(tmp_path, cfg)
    assert errors == [
        "nd:x: fallback 'pin_core' is pin_core, for the pytest runner; each_chip already runs each chip alone"
    ]


def test_fallback_on_loads(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["fallbacks"]["throttle"]["on"] = ["HANG"]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    assert load(path).steps[0].fallbacks[0].on == ("HANG",)


def test_fallback_on_bad(tmp_path):
    for on in (["PASS"], [], "HANG"):
        cfg = copy.deepcopy(BASE)
        cfg["fallbacks"]["throttle"]["on"] = on
        assert _errors(tmp_path, cfg) == ["fallback throttle: on must be a non-empty list of FAIL, HANG"], on


def test_pin_id_without_colons(tmp_path):
    assert any("pin_id without '::'" in e for e in _errors(tmp_path, _with_step(pin_id="tests/didt/x.py")))


MLA = {"check": "mla_determinism", "opts": ["--mla-determinism-reps=2500"], "fallbacks": []}


def test_mla_determinism_step_loads(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(_with_step(**MLA)))
    assert load(path).steps[0].check == "mla_determinism"


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"opts": []}, "needs --mla-determinism-reps=<runs >= 2>"),
        ({"opts": ["--mla-determinism-reps=1"]}, "needs --mla-determinism-reps=<runs >= 2>"),
        ({"opts": ["--mla-determinism-reps=x"]}, "needs --mla-determinism-reps=<runs >= 2>"),
        ({"fallbacks": ["throttle"]}, "is a gate step"),
        ({"pin_id": "a.py::t[p]"}, "is a gate step"),
        ({"runner": "each_chip"}, "needs the pytest runner"),
    ],
)
def test_mla_determinism_step_refused(tmp_path, changes, error):
    errors = _errors(tmp_path, _with_step(**{**MLA, **changes}))
    assert any(error in e for e in errors), errors
