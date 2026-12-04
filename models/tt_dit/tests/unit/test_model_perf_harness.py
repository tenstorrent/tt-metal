# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the perf harness: spec loading, bounds, metrics, the reference cache, run() and
the command line. A fake CPU runner stands in for a model, so no device is needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from models.tt_dit import model_perf
from models.tt_dit.perf import bounds, harness, metrics, runners
from models.tt_dit.perf.output import Output
from models.tt_dit.perf.spec import (
    SPECS_ROOT,
    ReferenceBasedModelPerfSpec,
    ReferenceFreeModelPerfSpec,
    SpecError,
    load_machines,
    load_perf_spec,
)

CPU = {"name": "cpu", "arch": "cpu", "system": "host", "mesh_shape": None, "topology": None}


def make_spec(**changes) -> ReferenceFreeModelPerfSpec:
    data = {
        "model_name": "fake",
        "model_component": {"name": "scale"},
        "accuracy_mode": {},
        "machine_spec": CPU,
        "input_spec": {"case": "n64", "n": 64, "seed": 0},
        "output_spec": {"kind": "tensor"},
        "perf_spec": {"time.total_s": {"high": 60.0}},
    }
    data.update(changes)
    return ReferenceFreeModelPerfSpec.from_dict(data)


# ----------------------------------------------------------------------------- a fake model


@runners.register("fake", "scale")
class FakeScaleRunner(runners.Runner):
    """Returns `scale * randn(n)`. `accuracy_mode.scale` plays the role of a lossy setting."""

    TT_ACCURACY_KEYS = frozenset()
    TORCH_ACCURACY_KEYS = frozenset({"scale", "noise"})
    INPUT_KEYS = frozenset({"n", "seed"})
    SUPPORTS_TORCH = True
    runs = 0

    def build(self, mesh_device) -> None:
        assert mesh_device is None

    def run(self) -> Output:
        type(self).runs += 1
        rng = np.random.default_rng(self.spec.input_spec["seed"])
        x = rng.standard_normal(self.spec.input_spec["n"])
        y = self.spec.accuracy_mode.get("scale", 1.0) * x + self.spec.accuracy_mode.get(
            "noise", 0.0
        ) * rng.standard_normal(x.size)
        return Output(kind="tensor", tensor=y, timings={"run": 0.5, "denoising": 0.4})


@pytest.fixture(autouse=True)
def _fake_model(monkeypatch, tmp_path):
    monkeypatch.setenv("TT_DIT_PERF_CACHE", str(tmp_path / "cache"))
    FakeScaleRunner.runs = 0


# ----------------------------------------------------------------------------- specs


def test_shipped_configs_load_and_validate():
    machines = load_machines()
    configs = sorted(SPECS_ROOT.glob("*/*/*/test_config.json"))
    assert configs, "no configs under perf_specs/"
    for path in configs:
        test = ReferenceFreeModelPerfSpec.from_json(path, machines=machines)
        assert path.parts[-2] == test.machine_spec["name"], f"{path}: folder and machine_spec disagree"
        runners.runner_for(test)
        for reference_dir in path.parent.glob("vs_*"):
            reference = ReferenceFreeModelPerfSpec.from_json(reference_dir / "reference_config.json", machines=machines)
            runners.runner_for(reference)
            ReferenceBasedModelPerfSpec(reference, test, load_perf_spec(reference_dir / "reference_perf_spec.json"))


def test_ids():
    assert make_spec().id == "fake.scale/default/cpu/n64"
    assert make_spec(accuracy_mode={"name": "lossy", "scale": 2}).id == "fake.scale/lossy/cpu/n64"
    hashed = make_spec(accuracy_mode={"scale": 2}).id.split("/")[1]
    assert len(hashed) == 8 and hashed != "default"
    spec = make_spec(model_component={"name": "scale", "overrides": {"b": "y", "a": "x"}})
    assert spec.id == "fake.scale[a=x,b=y]/default/cpu/n64"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"extra": 1}, "unknown keys"),
        ({"accuracy_mode": "default"}, "accuracy_mode must be an object"),
        ({"input_spec": {"n": 1}}, "needs a 'case'"),
        ({"perf_spec": {"x": {"low": 2, "high": 1}}}, "low > high"),
        ({"perf_spec": {"x": {"lo": 1}}}, "unknown bound keys"),
        ({"perf_spec": {"x": {"gate": "soft"}}}, "gate"),
        ({"machine_spec": "no-such-machine"}, "not in machines.json"),
    ],
)
def test_spec_errors(changes, message):
    with pytest.raises(SpecError, match=message):
        make_spec(**changes)


def test_machine_by_name():
    spec = make_spec(machine_spec="wh-galaxy-4x8")
    assert spec.machine_spec["mesh_shape"] == (4, 8)
    assert spec.machine_spec["arch"] == "wormhole_b0"


def test_reference_pairing_rules():
    test = make_spec()
    ReferenceBasedModelPerfSpec(make_spec(accuracy_mode={"scale": 2}), test, {})
    with pytest.raises(SpecError, match="input_spec differ"):
        ReferenceBasedModelPerfSpec(make_spec(input_spec={"case": "n64", "n": 65, "seed": 0}), test, {})
    with pytest.raises(SpecError, match="component"):
        ReferenceBasedModelPerfSpec(make_spec(model_component={"name": "other"}), test, {})


def test_runner_validation():
    with pytest.raises(SpecError, match="accuracy_mode keys"):
        runners.runner_for(make_spec(accuracy_mode={"bogus": 1}))
    with pytest.raises(SpecError, match="input_spec keys"):
        runners.runner_for(make_spec(input_spec={"case": "x", "bogus": 1}))
    with pytest.raises(SpecError, match="override"):
        runners.runner_for(make_spec(model_component={"name": "scale", "overrides": {"sdpa": "ring"}}))


# ----------------------------------------------------------------------------- bounds


def test_check_statuses_and_verdict():
    perf_spec = {
        "a": {"low": 1.0},
        "b": {"high": 1.0},
        "c": {"high": 1.0, "gate": "report"},
        "d": {"low": 0.0},
    }
    results = {r.name: r for r in bounds.check({"a": 2.0, "b": 2.0, "c": 2.0, "e": 5.0}, perf_spec, side="test")}
    assert results["a"].status == bounds.PASS
    assert results["b"].status == bounds.FAIL
    assert results["c"].status == bounds.REPORT_FAIL
    assert results["d"].status == bounds.MISSING
    assert results["e"].status == bounds.UNBOUNDED
    assert bounds.verdict(list(results.values())) == "fail"
    assert bounds.verdict([results["a"], results["c"], results["e"]]) == "pass"
    assert bounds.check({"x": float("nan")}, {"x": {"low": 0}}, side="test")[0].status == bounds.FAIL


def test_propose():
    proposed = bounds.propose(
        {"time.total_s": {"high": 10.0}, "acc.pcc": {"low": 0.99}},
        {"time.total_s": 8.0, "time.vae_s": 2.0, "acc.pcc": 0.999, "quality.clip": 31.0, "time.speedup": 1.5},
    )
    assert proposed["time.total_s"] == {"high": 10.0, "baseline": 8.0}
    assert proposed["time.vae_s"] == {"baseline": 2.0, "high": 2.1, "unit": "s"}
    assert proposed["acc.pcc"] == {"low": 0.99, "baseline": 0.999}
    assert proposed["quality.clip"] == {"baseline": 31.0}
    assert proposed["time.speedup"] == {"baseline": 1.5}


# ----------------------------------------------------------------------------- metrics


def test_colour_metrics():
    grey = np.full((2, 8, 8, 3), 128, np.uint8)
    blue = np.zeros((2, 8, 8, 3), np.uint8)
    blue[..., 2] = 255
    yellow = np.zeros((2, 8, 8, 3), np.uint8)
    yellow[..., :2] = 255
    assert metrics.colorfulness(grey) == pytest.approx(0.0)
    assert metrics.lab_b(grey) == pytest.approx(0.0, abs=0.1)
    assert metrics.lab_b(blue) < -100 < 0 < 90 < metrics.lab_b(yellow)
    assert metrics.colorfulness(blue) > 50


def test_clip_comparison_and_speedups():
    rng = np.random.default_rng(0)
    clip = rng.integers(0, 256, (4, 8, 8, 3), dtype=np.uint8)
    same = metrics.clip_comparison([clip], [clip.copy()])
    assert same["quality.psnr"] == float("inf")
    assert same["quality.pcc"] == pytest.approx(1.0)
    assert same["quality.lab_b_delta"] == pytest.approx(0.0)
    assert metrics.speedups({"run": 10.0, "vae": 1.0}, {"run": 5.0, "x": 1.0}) == {"time.speedup": 2.0}


def test_tensor_comparison_matches_utils_check():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(1000)
    b = a + 0.1 * rng.standard_normal(1000)
    values = metrics.tensor_comparison(a, b)
    assert values["acc.pcc"] == pytest.approx(np.corrcoef(a, b)[0, 1], rel=1e-9)
    assert values["acc.rmse_rel"] == pytest.approx(np.sqrt(np.mean((a - b) ** 2)) / a.std(ddof=1), rel=1e-9)


def test_reference_free_metrics_expand_wildcards(tmp_path):
    rng = np.random.default_rng(0)
    clip = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    spec = make_spec(output_spec={"kind": "video", "metrics": ["sanity.*", "quality.lab_b"]})
    out = Output(kind="video", clips=[clip], timings={"run": 1.0, "vae": 0.25}, extra={"expected_shape": (3, 8, 8, 3)})
    values = metrics.reference_free(spec, out, tmp_path)
    assert values["time.total_s"] == 1.0 and values["time.vae_s"] == 0.25
    assert values["sanity.shape_ok"] == 1.0
    assert {"sanity.std", "sanity.mean_frame_delta", "quality.lab_b"} <= set(values)
    assert "sanity.first_frame_pcc" not in values  # no seed image: not applicable
    with pytest.raises(metrics.MetricError, match="unknown metrics"):
        metrics.reference_free(make_spec(output_spec={"kind": "video", "metrics": ["quality.nope"]}), out, tmp_path)


# ----------------------------------------------------------------------------- run()


def test_run_reference_free(tmp_path):
    result = harness.run(make_spec(), output_dir=tmp_path / "out")
    assert result.verdict == "pass", result.errors
    written = json.loads((tmp_path / "out" / "result.json").read_text())
    assert written["verdict"] == "pass"
    assert {m["name"]: m["status"] for m in written["metrics"]}["time.total_s"] == "pass"


def test_run_fails_on_bound(tmp_path):
    result = harness.run(make_spec(perf_spec={"time.total_s": {"high": 0.1}}), output_dir=tmp_path)
    assert result.verdict == "fail" and result.exit_code == 1


def test_run_reference_flow(tmp_path):
    torch = pytest.importorskip("torch")
    del torch
    test = make_spec(accuracy_mode={"name": "noisy", "noise": 0.01})
    reference = make_spec(accuracy_mode={"name": "exact"}, perf_spec={})
    comparison = {"acc.pcc": {"low": 0.999}, "time.speedup": {"low": 0.5}}

    missing = harness.run(test, reference, comparison, output_dir=tmp_path / "a")
    assert missing.verdict == "error" and "ReferenceNotCached" in missing.errors[0]

    first = harness.run(test, reference, comparison, rerun_reference=True, output_dir=tmp_path / "b")
    assert first.verdict == "pass", first.errors
    assert first.info["reference_source"]["from"] == "run"
    assert FakeScaleRunner.runs == 2

    cached = harness.run(test, reference, comparison, output_dir=tmp_path / "c")
    assert cached.verdict == "pass", cached.errors
    assert cached.info["reference_source"]["from"] == "cache"
    assert FakeScaleRunner.runs == 3  # the reference did not run again
    by_name = {m.name: m for m in cached.metrics}
    assert by_name["acc.pcc"].side == "comparison" and by_name["acc.pcc"].value > 0.999
    assert by_name["time.speedup"].value == pytest.approx(1.0)

    bad = harness.run(make_spec(accuracy_mode={"noise": 1.0}), reference, comparison, output_dir=tmp_path / "d")
    assert bad.verdict == "fail"


def test_generate_baseline_writes_proposals(tmp_path):
    result = harness.run(
        make_spec(perf_spec={"time.total_s": {"high": 0.1}}), generate_baseline=True, output_dir=tmp_path
    )
    assert result.verdict == "pass"
    proposed = json.loads((tmp_path / "proposed_perf_spec.json").read_text())
    assert proposed["time.total_s"] == {"high": 0.1, "baseline": 0.5}
    assert proposed["time.denoising_s"]["high"] == pytest.approx(0.42)


# ----------------------------------------------------------------------------- command line


def write_config(path: Path, spec: ReferenceFreeModelPerfSpec) -> Path:
    path.write_text(json.dumps(spec.to_dict(), default=list))
    return path


def test_cli_exit_codes(tmp_path):
    good = write_config(tmp_path / "good.json", make_spec())
    bad = write_config(tmp_path / "bad.json", make_spec(perf_spec={"time.total_s": {"high": 0.1}}))
    broken = tmp_path / "broken.json"
    broken.write_text('{"model_name": "fake"}')
    assert model_perf.main(["--test_config", str(good), "--output_dir", str(tmp_path / "1")]) == 0
    assert model_perf.main(["--test_config", str(bad), "--output_dir", str(tmp_path / "2")]) == 1
    assert model_perf.main(["--test_config", str(broken)]) == 2
    with pytest.raises(SystemExit):
        model_perf.main(["--test_config", str(good), "--reference_config", str(good)])
