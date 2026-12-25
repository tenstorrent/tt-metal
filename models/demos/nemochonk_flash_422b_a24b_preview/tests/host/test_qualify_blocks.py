# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The B1 comparison runner must preserve gate failures and the Galaxy assignment."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file

from models.demos.nemochonk_flash_422b_a24b_preview.scripts import qualify_blocks as bench


def test_serving_moe_preflight_validates_both_prompts(tmp_path, monkeypatch, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import ORIGINAL_PROFILE

    primary, extra = tmp_path / "first", tmp_path / "held_out"
    primary.mkdir()
    extra.mkdir()
    other = dict(inputs=str(extra), golden=str(extra), start=53760)
    data = dict(profile=ORIGINAL_PROFILE, chunk_size=2560, inputs={"config": "abc"})
    (primary / "manifest.json").write_text(json.dumps(dict(data, tokens=[1] * 7680)))

    def second(token, **changes):
        values = dict(data, tokens=[token] * 56320)
        (extra / "manifest.json").write_text(json.dumps({**values, **changes}))

    seen = []
    monkeypatch.setattr(
        bench,
        "check_inputs",
        lambda cfg, ckpt, folder, manifest, block, starts: seen.append((folder, block, list(starts))),
    )
    env = dict(M5_BLOCK_INPUTS=primary, M5_GOLDEN=primary)
    second(2)
    with expect_error(ValueError, "one independent chunk"):
        bench.serving_moe_inputs({}, tmp_path, env)
    env["M5_MOE_EXTRA_REPLAYS"] = json.dumps([dict(other, start=51200)])
    with expect_error(ValueError, "one independent chunk"):
        bench.serving_moe_inputs({}, tmp_path, env)
    env["M5_MOE_EXTRA_REPLAYS"] = json.dumps([other])
    second(1)
    with expect_error(ValueError, "distinct"):
        bench.serving_moe_inputs({}, tmp_path, env)
    second(2, inputs={"config": "changed"})
    with expect_error(ValueError, "same checkpoint"):
        bench.serving_moe_inputs({}, tmp_path, env)
    assert not seen
    second(2)
    bench.serving_moe_inputs({}, tmp_path, env)
    assert seen == [(primary, "moe", [0, 2560, 5120]), (extra, "moe", [53760])]


@pytest.fixture
def environment(monkeypatch, tmp_path):
    for name in ("M5_CHECKPOINT", "M5_GOLDEN", "M5_BLOCK_INPUTS"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("M5_MOE_PIN_TWO", "1")
    monkeypatch.setenv("M5_MOE_BALANCE", "1")
    monkeypatch.setenv("M5_MOE_CALIBRATION", str(tmp_path))
    monkeypatch.setenv("M5_MOE_UP_RESIDUAL", "8")
    monkeypatch.setenv("M5_MOE_CONVERSION", "half-w1")
    monkeypatch.setenv("M5_MOE_EXTRA_REPLAYS", "[]")
    monkeypatch.setenv("M5_SWEEP_PAYLOADS", "1")
    monkeypatch.setenv("M5_GDP_PLACEMENT", "resident")
    monkeypatch.setenv("MOE_PERF_BARRIER", "0")
    return tmp_path


@pytest.mark.parametrize("reverse", [False, True])
def test_order_keeps_the_same_control_and_result(environment, monkeypatch, reverse):
    (environment / "manifest.json").write_text('{"records": {}}')
    monkeypatch.delenv("TT_METAL_MOCK_CLUSTER_DESC_PATH", raising=False)
    monkeypatch.setattr(bench, "load_config", lambda checkpoint: {})
    monkeypatch.setattr(bench, "check_inputs", lambda *args: 40)
    seen = []

    def run(cfg, block, starts, root, env, trays):
        seen.append(root.name)
        assert block == "gdp"
        return env["M5_GDP_PLACEMENT"], []

    def compare(cfg, candidate, control, *, records):
        assert (candidate, control) == ("single", "standard")
        return dict(
            timing_cases=80, timing_passes=80, original_cases=40, original_passes=40, stored_cases=0, stored_passes=0
        )

    monkeypatch.setattr(bench, "_benchmark", run)
    monkeypatch.setattr(bench, "scan_sweep", compare)
    output = environment / "timings"
    bench.qualify("gdp-single", output, candidate_first=reverse)
    report = json.loads((output / "report.json").read_text())
    order = ["control", "candidate"]
    assert report["run_order"] == seen == (order[::-1] if reverse else order)
    assert report["gates_passed"]


@pytest.mark.parametrize("trial", ["baseline", "dsa-qkv"])
def test_reversing_a_single_run_is_an_error(trial, tmp_path, expect_error):
    with expect_error(ValueError, "separate control"):
        bench.qualify(trial, tmp_path, candidate_first=True)


def test_alternate_environment_does_not_inherit_an_unrelated_trial(environment):
    _, control, trial = bench._TRIALS["gdp-resident"]
    for opts, placement in ((control, "single"), (trial, "resident")):
        env = bench._environment(1, opts, range(0, 2560, 2560))
        assert env["M5_GDP_PLACEMENT"] == placement
        assert "M5_MOE_PIN_TWO" not in env and "M5_SWEEP_PAYLOADS" not in env
        assert env["M5_RANK"] == env["M5_SWEEP_BLOCKS"] == env["MOE_PERF_BARRIER"] == "1"
    _, control, trial = bench._TRIALS["moe-gather"]
    env = bench._environment(0, trial, bench.moe_fixture_starts(2560, 2))
    assert env["M5_HEAD_GATHER"] == "1" and env["M5_MOE_CHUNKS"] == "2" and env["M5_MOE_START"] == "2560"
    assert "M5_GDP_PLACEMENT" not in env and "M5_MOE_PIN_TWO" not in env
    assert "M5_MOE_CALIBRATION" not in env and "M5_MOE_EXTRA_REPLAYS" not in env
    assert "M5_MOE_UP_RESIDUAL" not in env and "M5_MOE_CONVERSION" not in env
    _, control, trial = bench._TRIALS["gdp-paths"]
    for variant, expected in ((control, "0"), (trial, "1")):
        env = bench._environment(0, variant, bench.moe_fixture_starts(0, 1))
        assert env["M5_PARALLEL_GDP_SCAN"] == expected
        assert "M5_GDP_PLACEMENT" not in env
    _, control, trial = bench._TRIALS["gdp-width"]
    for variant, expected in ((control, "0"), (trial, "1")):
        env = bench._environment(0, variant, bench.moe_fixture_starts(0, 1))
        assert env["M5_GDP_COMPACT_STATE"] == expected
    _, control, trial = bench._TRIALS["gdp-direct"]
    for variant, expected in ((control, "0"), (trial, "1")):
        env = bench._environment(0, variant, bench.moe_fixture_starts(0, 1))
        assert env["M5_GDP_DIRECT_PREP"] == expected
        assert "M5_GDP_PLACEMENT" not in env
    _, control, trial = bench._TRIALS["moe-schedule"]
    for variant, expected in ((control, "0"), (trial, "1")):
        env = bench._environment(0, variant, bench.moe_fixture_starts(0, 1))
        assert env["M5_MOE_PIN_TWO"] == expected
        assert "M5_HEAD_GATHER" not in env


def test_placement_only_changes_expert_assignment(environment):
    _, control, trial = bench._TRIALS["moe-placement"]
    for variant, expected in ((control, "0"), (trial, "1")):
        env = bench._environment(0, variant, bench.moe_fixture_starts(0, 1))
        assert env["M5_MOE_BALANCE"] == expected
        assert "M5_HEAD_GATHER" not in env and "M5_MOE_PIN_TWO" not in env
    assert "M5_MOE_BALANCE" not in bench._environment(0, {}, [0])


def test_header_check_validates_the_actual_offset_and_dtype(environment, monkeypatch, expect_error):
    tmp = environment
    monkeypatch.setattr(bench, "_cases", lambda cfg, block, rank: [("gdp", 2)] if rank == 0 else [])
    manifest = dict(
        profile="torch-fp32-bf16-weights-no-fp8", chunk_size=2560, tokens=[0] * 2560, inputs={}, records={"0-L2": "a"}
    )
    meta = dict(layer="2", source="a", checkpoint_inputs="{}")
    cfg = dict(hidden_size=2)

    def check(dtype="float32"):
        x = np.ones((2560, 2), dtype=dtype)
        save_file({"attn_norm": x, "attn_out": x.copy()}, tmp / "0-L2.safetensors", metadata=meta)
        return bench.check_inputs(cfg, tmp, tmp, manifest, "gdp", [0])

    assert check() == 1
    with expect_error(ValueError, "invalid attn"):
        check("float16")
    meta["source"] = "other"
    with expect_error(ValueError, "source mismatch"):
        check()
    with expect_error(ValueError, "complete FP32"):
        bench.check_inputs(cfg, tmp, tmp, manifest, "moe", [2560])


def test_preserve_finished_measurements_on_failure(tmp_path, expect_error):
    (tmp_path / "tests.xml").write_text('<testsuite><testcase name="moe5"><failure/></testcase></testsuite>')
    rows = [
        dict(
            block="moe",
            layer=5,
            start=j,
            fabric_payload_bytes=7232,
            moe_perf_barrier=True,
            owner_profile={"chips": list(range(16))},
            dispatch_traffic={"route_words_checked": True},
        )
        for j in (0, 2560, 5120)
    ]

    def check(code=1):
        (tmp_path / "tests.log").write_text("".join("Flash block " + json.dumps(r) + "\n" for r in rows))
        return bench._read_run(tmp_path, [("moe", 5)], [0, 2560, 5120], code)

    assert check() == (rows, ["moe5"])
    with expect_error(RuntimeError, "Incomplete pytest"):
        check(code=0)
    rows[-1]["moe_perf_barrier"] = False
    with expect_error(ValueError, "synchronized"):
        check()
    rows[-1].update(moe_perf_barrier=True, owner_profile={})
    with expect_error(ValueError, "chip map"):
        check()
    rows[-1]["start"] = 0
    with expect_error(RuntimeError, "duplicate"):
        check()


@pytest.mark.parametrize("status", ["skipped", "error"])
def test_reject_unmeasured_test(tmp_path, expect_error, status):
    (tmp_path / "tests.xml").write_text(f'<testsuite><testcase name="ffn0"><{status}/></testcase></testsuite>')
    with expect_error(RuntimeError, "Incomplete pytest"):
        bench._read_run(tmp_path, [("ffn", 0)], [0], 0)


@pytest.mark.parametrize("problem", ["overlap", "changed", "missing", None])
def test_run_both_halves_with_same_devices(environment, problem, monkeypatch, expect_error):
    cfg = bench.load_config(Path(__file__).resolve().parents[1] / "fixtures")
    trays = {"bottom": list(range(16, 32))} if problem == "changed" else {}

    def run(args, *, env, stdout, **kwargs):
        rank = int(env["M5_RANK"])
        half = ("top", "bottom")[rank]
        assert args[args.index("--half") + 1] == half
        assert args[args.index("-k") + 1] == "dsa"
        assert Path(env["M5_PROFILE_DIR"]).parent == environment / half
        first = 0 if rank == 0 or problem == "overlap" else 16
        devices = list(range(first, first + 16))
        if rank == 1 and problem == "changed":
            devices.reverse()
        print("Generated host binding", file=stdout)
        if problem != "missing":
            print(f"4x4 stage, {half} half: TT_VISIBLE_DEVICES=" + ",".join(map(str, devices)), file=stdout)
        for kind, layer in bench._cases(cfg, "dsa", rank):
            for position in bench.TRACE_US[kind]:
                row = dict(block=kind, layer=layer, start=position, fabric_payload_bytes=7232)
                print("Flash block " + json.dumps(row), file=stdout)
        Path(args[-1].split("=", 1)[1]).write_text("<testsuite>" + "<testcase/>" * 6 + "</testsuite>")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", run)

    def measure():
        return bench._benchmark(cfg, "dsa", [0], environment, {}, trays)

    if problem:
        with expect_error(ValueError, "Overlapping|Changed|Missing"):
            measure()
    else:
        stages, failures = measure()
        assert [len(rows) for rows in stages] == [24, 24] and not failures
        assert trays == dict(top=list(range(16)), bottom=list(range(16, 32)))
