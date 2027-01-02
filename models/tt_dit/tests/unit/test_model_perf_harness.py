# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the perf harness: spec loading, bounds, metrics, the reference cache, run() and
the command line. A fake CPU runner stands in for a model, so no device is needed."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from models.tt_dit.perf import bounds, harness, metrics
from models.tt_dit.perf import runner as runners
from models.tt_dit.perf.output import Output
from models.tt_dit.perf.spec import (
    REFERENCE_CONFIG,
    REFERENCE_PERF_SPEC,
    SPECS_ROOT,
    ReferenceBasedModelPerfSpec,
    ReferenceFreeModelPerfSpec,
    SpecError,
    load_machines,
)
from models.tt_dit.tools import model_perf


def make_spec(**changes) -> ReferenceFreeModelPerfSpec:
    data = {
        "model_name": "fake",
        "model_component": {"name": "scale"},
        "accuracy_mode": {},
        "machine_spec": "cpu",
        "input_spec": {"case": "n64", "n": 64, "seed": 0},
        "output_spec": {"kind": "tensor"},
        "perf_spec": {"time.total_s": {"high": 60.0}},
    }
    data.update(changes)
    return ReferenceFreeModelPerfSpec.from_dict(data)


def make_reference(test: ReferenceFreeModelPerfSpec, perf_spec=None, **changes) -> ReferenceBasedModelPerfSpec:
    """`test` against an exact fake reference (or one with `changes`), bounded by `perf_spec`."""
    reference = make_spec(**{"accuracy_mode": {"name": "exact"}, "perf_spec": {}, **changes})
    return ReferenceBasedModelPerfSpec(reference, test, {} if perf_spec is None else perf_spec)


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
    monkeypatch.setenv("TT_DIT_TEST_GOLDEN_CACHE_DIR", str(tmp_path / "golden"))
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
            reference = ReferenceBasedModelPerfSpec.from_json(
                reference_dir / REFERENCE_CONFIG, test, reference_dir / REFERENCE_PERF_SPEC, machines=machines
            )
            runners.runner_for(reference.reference_model_spec)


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
        ({"machine_spec": {"name": "cpu", "arch": "cpu", "mesh_shape": None}}, "must name a machine"),
    ],
)
def test_spec_errors(changes, message, expect_error):
    with expect_error(SpecError, message):
        make_spec(**changes)


def test_machine_by_name():
    spec = make_spec(machine_spec="wh-galaxy-4x8")
    assert spec.machine_spec["mesh_shape"] == (4, 8)
    assert spec.machine_spec["arch"] == "wormhole_b0"


def test_reference_pairing_rules(expect_error):
    test = make_spec()
    ReferenceBasedModelPerfSpec(make_spec(accuracy_mode={"scale": 2}), test, {})
    with expect_error(SpecError, "low > high"):
        ReferenceBasedModelPerfSpec(make_spec(), test, {"acc.pcc": {"low": 2, "high": 1}}, source="vs_x")
    with expect_error(SpecError, "input_spec differ"):
        ReferenceBasedModelPerfSpec(make_spec(input_spec={"case": "n64", "n": 65, "seed": 0}), test, {})
    with expect_error(SpecError, "component"):
        ReferenceBasedModelPerfSpec(make_spec(model_component={"name": "other"}), test, {})


def test_runner_validation(expect_error):
    with expect_error(SpecError, "accuracy_mode keys"):
        runners.runner_for(make_spec(accuracy_mode={"bogus": 1}))
    with expect_error(SpecError, "input_spec keys"):
        runners.runner_for(make_spec(input_spec={"case": "x", "bogus": 1}))
    with expect_error(SpecError, "override"):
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
    # PSNR of identical clips is +inf: within a low bound, outside a high one.
    assert bounds.check({"x": float("inf")}, {"x": {"low": 35}}, side="test")[0].status == bounds.PASS
    assert bounds.check({"x": float("inf")}, {"x": {"high": 35}}, side="test")[0].status == bounds.FAIL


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


def test_reference_free_metrics_expand_wildcards(expect_error):
    rng = np.random.default_rng(0)
    clip = rng.integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
    spec = make_spec(output_spec={"kind": "video", "metrics": ["sanity.*", "quality.lab_b"]})
    out = Output(kind="video", clips=[clip], timings={"run": 1.0, "vae": 0.25}, extra={"expected_shape": (3, 8, 8, 3)})
    values = metrics.reference_free(spec, out)
    assert values["time.total_s"] == 1.0 and values["time.vae_s"] == 0.25
    assert values["sanity.shape_ok"] == 1.0
    assert {"sanity.std", "sanity.mean_frame_delta", "quality.lab_b"} <= set(values)
    assert "sanity.first_frame_pcc" not in values  # no seed image: not applicable
    # An unknown metric is refused by validate, before the model runs; reference_free does not check again.
    with expect_error(metrics.MetricError, "unknown metrics"):
        harness.validate(make_spec(output_spec={"kind": "video", "metrics": ["quality.nope"]}))


def test_scored_dimensions(monkeypatch, expect_error):
    def video_spec(requested, perf_spec=None):
        return make_spec(output_spec={"kind": "video", "metrics": requested}, perf_spec=perf_spec or {})

    assert metrics.scored_dimensions(video_spec(["sanity.*"])) == []
    assert metrics.scored_dimensions(video_spec(["quality.vbench.*"])) == list(metrics.VBENCH_DIMENSIONS)
    bounded = {"quality.vbench.imaging_quality": {"low": 0.5}, "quality.vbench.subject_consistency": {"low": 0.9}}
    assert metrics.scored_dimensions(video_spec(["quality.vbench.*", "quality.clip"], bounded)) == [
        "subject_consistency",
        "imaging_quality",
        "clip_score",
    ]
    # VBench is slow, so only a quality.vbench.* pattern asks for it; quality.* means the cheap ones and CLIP.
    assert metrics.scored_dimensions(video_spec(["quality.*"])) == ["clip_score"]
    with expect_error(metrics.MetricError, "unknown VBench dimensions"):
        metrics.scored_dimensions(video_spec(["quality.vbench.aesthetic_quality"]))

    monkeypatch.delenv("VBENCH_SCORER", raising=False)
    assert metrics.scorer_backend({"arch": "blackhole"}) == "tt"
    assert metrics.scorer_backend({"arch": "wormhole_b0"}) == "cpu"
    assert metrics.scorer_backend({"arch": "cpu"}) == "cpu"
    monkeypatch.setenv("VBENCH_SCORER", "cpu")
    assert metrics.scorer_backend({"arch": "blackhole"}) == "cpu"
    monkeypatch.setenv("VBENCH_SCORER", "gpu")
    with expect_error(metrics.MetricError, "VBENCH_SCORER"):
        metrics.scorer_backend({"arch": "blackhole"})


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
    reference = make_reference(test, {"acc.pcc": {"low": 0.999}, "time.speedup": {"low": 0.5}})

    missing = harness.run(test, reference, output_dir=tmp_path / "a")
    assert missing.verdict == "error" and "ReferenceNotCached" in missing.errors[0]

    first = harness.run(test, reference, rerun_reference=True, output_dir=tmp_path / "b")
    assert first.verdict == "pass", first.errors
    assert first.info["reference_source"]["from"] == "run"
    assert FakeScaleRunner.runs == 2

    cached = harness.run(test, reference, output_dir=tmp_path / "c")
    assert cached.verdict == "pass", cached.errors
    assert cached.info["reference_source"]["from"] == "cache"
    assert FakeScaleRunner.runs == 3  # the reference did not run again
    by_name = {m.name: m for m in cached.metrics}
    assert by_name["acc.pcc"].side == "comparison" and by_name["acc.pcc"].value > 0.999
    assert by_name["time.speedup"].value == pytest.approx(1.0)

    bad_test = make_spec(accuracy_mode={"noise": 1.0})
    bad = harness.run(bad_test, dataclasses.replace(reference, test_model_spec=bad_test), output_dir=tmp_path / "d")
    assert bad.verdict == "fail"

    wrong = harness.run(bad_test, reference, output_dir=tmp_path / "e")
    assert wrong.verdict == "error" and f"is for {test.id}" in wrong.errors[0]


def test_generate_baseline_writes_proposals(tmp_path):
    result = harness.run(
        make_spec(perf_spec={"time.total_s": {"high": 0.1}}), generate_baseline=True, output_dir=tmp_path
    )
    assert result.verdict == "pass"
    proposed = json.loads((tmp_path / "proposed_perf_spec.json").read_text())
    assert proposed["time.total_s"] == {"high": 0.1, "baseline": 0.5}
    assert proposed["time.denoising_s"]["high"] == pytest.approx(0.42)


def test_generate_baseline_proposes_reference_spec(tmp_path):
    """A reference-based spec with no bounds yet: the run proposes them, and writes the whole spec as a
    `vs_<name>/` folder that loads back."""
    pytest.importorskip("torch")
    test = make_spec(accuracy_mode={"name": "noisy", "noise": 0.01})
    reference = make_reference(test)
    result = harness.run(test, reference, rerun_reference=True, generate_baseline=True, output_dir=tmp_path)
    assert result.verdict == "pass", result.errors
    folder = tmp_path / harness.PROPOSED_REFERENCE
    loaded = ReferenceBasedModelPerfSpec.from_json(folder / REFERENCE_CONFIG, test, folder / REFERENCE_PERF_SPEC)
    assert loaded.reference_model_spec.identity() == reference.reference_model_spec.identity()
    assert json.loads((folder / REFERENCE_CONFIG).read_text())["machine_spec"] == "cpu"
    assert loaded.perf_spec["acc.pcc"]["baseline"] > 0.999
    assert harness.run(test, loaded, output_dir=tmp_path / "again").verdict == "pass"


# ----------------------------------------------------------------------------- compare_results()


def test_run_then_compare_results(tmp_path):
    pytest.importorskip("torch")
    reference = harness.run(make_spec(accuracy_mode={"name": "exact"}), output_dir=tmp_path / "ref")
    test = harness.run(make_spec(accuracy_mode={"name": "noisy", "noise": 0.01}), output_dir=tmp_path / "test")
    assert reference.verdict == test.verdict == "pass"
    assert FakeScaleRunner.runs == 2

    comparison = {"acc.pcc": {"low": 0.999}, "time.speedup": {"low": 0.5}}
    result = harness.compare_results(tmp_path / "ref", tmp_path / "test", comparison)
    assert result.verdict == "pass", result.errors
    assert FakeScaleRunner.runs == 2  # nothing ran again
    assert result.test_id.endswith("/noisy/cpu/n64") and result.reference_id.endswith("/exact/cpu/n64")
    assert result.output_dir == tmp_path / "test" / "vs_ref"
    written = json.loads((tmp_path / "test" / "vs_ref" / "result.json").read_text())
    by_name = {m["name"]: m for m in written["metrics"]}
    assert {m["side"] for m in written["metrics"]} == {"comparison"}
    assert by_name["acc.pcc"]["value"] > 0.999 and by_name["time.speedup"]["value"] == pytest.approx(1.0)
    assert written["reference_source"]["path"] == str(tmp_path / "ref")

    strict = {"acc.pcc": {"low": 0.9999999}}
    assert (
        harness.compare_results(tmp_path / "ref", tmp_path / "test", strict, output_dir=tmp_path / "s").verdict
        == "fail"
    )
    baseline = harness.compare_results(
        tmp_path / "ref", tmp_path / "test", strict, generate_baseline=True, output_dir=tmp_path / "b"
    )
    assert baseline.verdict == "pass"
    proposed = tmp_path / "b" / harness.PROPOSED_REFERENCE
    assert "baseline" in json.loads((proposed / REFERENCE_PERF_SPEC).read_text())["acc.pcc"]
    assert json.loads((proposed / REFERENCE_CONFIG).read_text())["accuracy_mode"] == {"name": "exact"}


def test_compare_results_errors(tmp_path):
    pytest.importorskip("torch")
    harness.run(make_spec(), output_dir=tmp_path / "a")
    harness.run(make_spec(input_spec={"case": "n32", "n": 32, "seed": 0}), output_dir=tmp_path / "b")
    harness.run(make_spec(), output_dir=tmp_path / "unsaved")
    (tmp_path / "unsaved" / "output.pt").unlink()
    for name, message in {"b": "input_spec differ", "unsaved": "no output.pt", "missing": "no meta.json"}.items():
        result = harness.compare_results(tmp_path / "a", tmp_path / name, {}, output_dir=tmp_path / f"vs_{name}")
        assert result.verdict == "error" and message in result.errors[0], (name, result.errors)
        assert (tmp_path / f"vs_{name}" / "result.json").is_file()


def test_saved_video_is_exact(tmp_path, expect_error):
    pytest.importorskip("av")
    from models.tt_dit.perf import cache

    rng = np.random.default_rng(0)
    clips = [rng.integers(0, 256, size=(5, 32, 48, 3), dtype=np.uint8) for _ in range(2)]  # noise: no codec keeps it
    output = Output(kind="video", clips=clips, timings={"run": 1.0}, fps=8, seeds=[1, 2])
    spec = make_spec(output_spec={"kind": "video"})
    cache.save_output(tmp_path, spec, output, {"commit": "abc"})
    loaded, meta = cache.load_output(tmp_path)
    assert meta["id"] == spec.id and meta["commit"] == "abc" and loaded.seeds == [1, 2] and loaded.fps == 8
    assert all(np.array_equal(a, b) for a, b in zip(loaded.clips, clips))
    assert (tmp_path / "output_0.mp4").is_file()  # to watch, and for the quality metrics

    image = Output(kind="image", clips=[clips[0][0]], fps=8)
    cache.save_output(tmp_path / "image", make_spec(output_spec={"kind": "image"}), image, {})
    assert np.array_equal(cache.load_output(tmp_path / "image")[0].clips[0], clips[0][0])

    (tmp_path / "output_1.mkv").unlink()
    with expect_error(cache.OutputNotSaved, "has no output_1.mkv"):
        cache.load_output(tmp_path)


def test_bf16_tensor_saved_exactly(tmp_path):
    torch = pytest.importorskip("torch")
    from models.tt_dit.perf import cache

    out = torch.randn(4, 33, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    cache.save_output(tmp_path, make_spec(), Output(kind="tensor", tensor=out), {})
    loaded = cache.load_output(tmp_path)[0].tensor
    assert loaded.dtype == torch.bfloat16 and torch.equal(loaded, out)
    upcast = metrics.tensor_comparison(out.float() * 1.01, out.float())
    assert metrics.tensor_comparison(out.float() * 1.01, loaded) == pytest.approx(upcast)


def test_torch_block_reference_keyed_by_block(tmp_path, monkeypatch):
    """Two blocks with the same inputs get their own golden entries, not one another's output."""
    torch = pytest.importorskip("torch")
    from models.tt_dit.models.transformers.wan2_2 import block_io

    monkeypatch.delenv("TT_DIT_TEST_GOLDEN_CACHE_DIR", raising=False)

    class Scale(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(float(scale)))

        def forward(self, *, hidden_states, **kwargs):
            return hidden_states * self.scale

    generator = torch.Generator().manual_seed(0)
    inputs = block_io.BlockInputs(
        *(torch.randn(shape, generator=generator) for shape in [(1, 4, 8)] * 3 + [(1, 4, 1, 2)] * 2), key="tiny"
    )

    def reference(block, index):
        return block_io.torch_block_reference(block, inputs, commit_hash="c", block_index=index, golden_dir=tmp_path)

    zero, five = reference(Scale(1), 0), reference(Scale(5), 5)
    assert torch.equal(five, 5 * zero)
    assert torch.equal(reference(Scale(-1), 5), five)  # from the cache: the block-5 entry, not block 0's
    assert torch.equal(reference(Scale(-1), 0), zero)


# ----------------------------------------------------------------------------- steps


def test_steps_compose_as_run_does(tmp_path):
    """run_model, save_run, load_run and score_comparison called by hand, and compare_results on the cached
    reference, give run()'s comparison."""
    pytest.importorskip("torch")
    test = make_spec(accuracy_mode={"name": "noisy", "noise": 0.01})
    comparison = {"acc.pcc": {"low": 0.999}}
    reference = make_reference(test, comparison)

    reference_output = harness.run_model(reference.reference_model_spec)
    assert reference_output.spec is reference.reference_model_spec and reference_output.output.tensor is not None
    harness.save_run(reference_output, tmp_path / "ref", {"commit": "abc"})
    harness.save_run(harness.run_model(test), tmp_path / "test")
    loaded_reference, meta = harness.load_run(tmp_path / "ref")
    loaded_test, _ = harness.load_run(tmp_path / "test")
    assert meta["commit"] == "abc" and loaded_reference.spec.id == reference.reference_model_spec.id
    loaded = ReferenceBasedModelPerfSpec(loaded_reference.spec, loaded_test.spec, comparison)
    by_hand = harness.score_comparison(loaded, loaded_reference.output, loaded_test.output)
    combined = harness.run(test, reference, rerun_reference=True, output_dir=tmp_path / "run")
    combined_values = {m.name: m.value for m in combined.metrics if m.side == "comparison"}
    assert by_hand.values == pytest.approx(combined_values)
    from models.tt_dit.perf import cache

    # The cache entry run() stored is a run directory like any other.
    separate = harness.compare_results(cache.entry_dir(reference.reference_model_spec), tmp_path / "run", comparison)
    assert {m.name: m.value for m in separate.metrics} == pytest.approx(combined_values)
    assert {m.name: m.status for m in by_hand.checked}["acc.pcc"] == "pass"


def test_validate_and_get_reference(tmp_path, expect_error):
    pytest.importorskip("torch")
    test = make_spec()
    reference = make_reference(test)
    harness.validate(test, reference)
    with expect_error(SpecError, f"is for {test.id}"):
        harness.validate(make_spec(accuracy_mode={"scale": 3}), reference)
    with expect_error(SpecError, "accuracy_mode keys"):  # the reference's runner is checked too
        harness.validate(test, make_reference(test, accuracy_mode={"bogus": 1}))
    with expect_error(SpecError, "does not support quad Galaxy machines yet"):
        harness.validate(make_spec(machine_spec="bh-quad-4x32"))
    with expect_error(SpecError, "does not support quad Galaxy machines yet"):  # the reference side too
        harness.validate(test, make_reference(test, machine_spec="bh-quad-4x32"))
    quad = harness.run(make_spec(machine_spec="bh-quad-4x32"), output_dir=tmp_path / "quad")
    assert quad.verdict == "error" and FakeScaleRunner.runs == 0  # refused before anything runs
    from models.tt_dit.perf import cache

    with expect_error(cache.ReferenceNotCached, "--rerun_reference"):
        harness.get_reference(reference)
    _, source = harness.get_reference(reference, rerun=True, commit="abc")
    assert source["from"] == "run" and source["commit"] == "abc" and FakeScaleRunner.runs == 1
    _, source = harness.get_reference(reference)
    assert source["from"] == "cache" and FakeScaleRunner.runs == 1


def test_failed_rerun_keeps_cached_reference(monkeypatch, expect_error):
    pytest.importorskip("torch")
    from models.tt_dit.perf import cache

    reference = make_reference(make_spec())
    entry = cache.entry_dir(reference.reference_model_spec)
    harness.get_reference(reference, rerun=True)
    before = (entry / "output.pt").read_bytes()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(cache, "save_output", broken)
    with expect_error(OSError, "disk full"):
        harness.get_reference(reference, rerun=True)
    assert (entry / "output.pt").read_bytes() == before
    assert [p.name for p in entry.parent.iterdir()] == [entry.name]


def test_rerun_swaps_reference_in_whole(monkeypatch, expect_error):
    """The new entry replaces the old one by renames; if putting it in place fails, the old entry is back."""
    pytest.importorskip("torch")
    from models.tt_dit.perf import cache

    reference = make_reference(make_spec())
    entry = cache.entry_dir(reference.reference_model_spec)
    harness.get_reference(reference, rerun=True)
    (entry / "old_marker").touch()  # tells the old entry from a new one

    rename = Path.rename

    def staging_rename_fails(self, target):
        if Path(target) == entry and ".old." not in self.name:
            raise KeyboardInterrupt("interrupted")  # after the old entry moved aside, before the new one is in
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", staging_rename_fails)
    with expect_error(KeyboardInterrupt, "interrupted"):
        harness.get_reference(reference, rerun=True)
    assert (entry / "old_marker").is_file() and (entry / "output.pt").is_file()
    assert [p.name for p in entry.parent.iterdir()] == [entry.name]

    monkeypatch.setattr(Path, "rename", rename)
    harness.get_reference(reference, rerun=True)
    assert not (entry / "old_marker").exists() and (entry / "output.pt").is_file()
    assert [p.name for p in entry.parent.iterdir()] == [entry.name]  # the old entry deleted after the swap


def test_finish_result_verdicts(tmp_path):
    result = harness.RunResult(verdict="error", test_id="t", output_dir=tmp_path)
    passed = harness.Scores({"x": 1.0}, bounds.check({"x": 1.0}, {"x": {"low": 0.5}}, side="test"))
    failed = harness.Scores({"y": 0.0}, bounds.check({"y": 0.0}, {"y": {"low": 0.5}}, side="comparison"))
    harness.finish_result(result, [passed])
    assert result.verdict == "pass" and [m.name for m in result.metrics] == ["x"]
    harness.finish_result(result, [passed, failed])
    assert result.verdict == "fail"
    harness.finish_result(result, [passed, failed], proposals={"proposed_perf_spec.json": {"x": {"baseline": 1.0}}})
    assert result.verdict == "pass" and (tmp_path / "proposed_perf_spec.json").is_file()


# ----------------------------------------------------------------------------- command line


def write_config(path: Path, spec: ReferenceFreeModelPerfSpec) -> Path:
    path.write_text(json.dumps(spec.to_config()))
    return path


def test_cli_exit_codes(tmp_path, expect_error):
    good = write_config(tmp_path / "good.json", make_spec())
    bad = write_config(tmp_path / "bad.json", make_spec(perf_spec={"time.total_s": {"high": 0.1}}))
    broken = tmp_path / "broken.json"
    broken.write_text('{"model_name": "fake"}')
    assert model_perf.main(["--test_config", str(good), "--output_dir", str(tmp_path / "1")]) == 0
    assert model_perf.main(["--test_config", str(bad), "--output_dir", str(tmp_path / "2")]) == 1
    assert model_perf.main(["--test_config", str(broken)]) == 2
    with expect_error(SystemExit, "2"):
        model_perf.main(["--test_config", str(good), "--reference_config", str(good)])
    with expect_error(SystemExit, "2"):
        model_perf.main(["--test_config", str(good), "--test_run", str(tmp_path)])


def test_cli_compare_runs(tmp_path, expect_error):
    pytest.importorskip("torch")
    reference = write_config(tmp_path / "ref.json", make_spec(accuracy_mode={"name": "exact"}))
    test = write_config(tmp_path / "test.json", make_spec())
    bounds_file = tmp_path / "bounds.json"
    bounds_file.write_text(json.dumps({"acc.pcc": {"low": 0.999}}))
    assert model_perf.main(["--test_config", str(reference), "--output_dir", str(tmp_path / "r")]) == 0
    assert model_perf.main(["--test_config", str(test), "--output_dir", str(tmp_path / "t")]) == 0
    compare = ["--test_run", str(tmp_path / "t"), "--reference_perf_spec", str(bounds_file)]
    assert model_perf.main([*compare, "--reference_run", str(tmp_path / "r")]) == 0
    assert (tmp_path / "t" / "vs_r" / "result.json").is_file()
    assert model_perf.main([*compare, "--reference_config", str(reference)]) == 2  # not in the cache
    baseline = ["--test_config", str(test), "--reference_config", str(reference), "--generate_baseline"]
    assert model_perf.main([*baseline, "--rerun_reference", "--output_dir", str(tmp_path / "g")]) == 0
    assert (tmp_path / "g" / harness.PROPOSED_REFERENCE / REFERENCE_PERF_SPEC).is_file()
    for bad in (
        ["--test_run", str(tmp_path / "t")],
        [*compare, "--reference_run", str(tmp_path / "r"), "--reference_config", str(reference)],
        ["--test_config", str(test), "--reference_run", str(tmp_path / "r"), "--reference_perf_spec", str(bounds_file)],
        ["--test_config", str(test), "--test_run", str(tmp_path / "t")],
    ):
        with expect_error(SystemExit, "2"):
            model_perf.main(bad)


# ----------------------------------------------------------------------------- scored metrics


@runners.register("fake", "video")
class FakeVideoRunner(runners.Runner):
    """Four random 5-frame clips at 32x32, with a prompt, like a video pipeline."""

    TORCH_ACCURACY_KEYS = frozenset()
    INPUT_KEYS = frozenset({"seeds"})
    SUPPORTS_TORCH = True

    def build(self, mesh_device) -> None:
        pass

    def run(self) -> Output:
        rng = np.random.default_rng(0)
        clips = [rng.integers(0, 256, (5, 32, 32, 3), dtype=np.uint8) for _ in self.spec.input_spec["seeds"]]
        return Output(kind="video", clips=clips, timings={"run": 1.0}, prompt="a cat", seeds=[0, 1])


@pytest.fixture
def fake_scorer(monkeypatch):
    """Replace the VBench scorer: each clip scores its index / 10 on every metric, and calls are recorded."""
    pytest.importorskip("torch")
    pytest.importorskip("av")
    from models.tt_dit.vbench_tt import scorer

    calls = {"score": [], "close": []}

    def score_clip(path, *, prompt, dimensions, backend):
        calls["score"].append((Path(path).name, prompt, tuple(dimensions), backend))
        index = int(Path(path).stem.split("_")[-1])
        return {dim: index / 10 for dim in dimensions}

    monkeypatch.setattr(scorer, "score_clip", score_clip)
    monkeypatch.setattr(scorer, "close_scorer", lambda backend: calls["close"].append(backend))
    monkeypatch.delenv("VBENCH_SCORER", raising=False)
    return calls


def video_spec(**changes) -> ReferenceFreeModelPerfSpec:
    data = {
        "model_component": {"name": "video"},
        "input_spec": {"case": "two", "seeds": [0, 1]},
        "output_spec": {"kind": "video", "metrics": ["quality.vbench.*", "quality.clip"]},
        "perf_spec": {"quality.vbench.imaging_quality": {"low": 0.01}, "quality.clip": {"low": 0.0}},
    }
    data.update(changes)
    return make_spec(**data)


def test_run_scores_in_process(tmp_path, fake_scorer):
    result = harness.run(video_spec(), output_dir=tmp_path)
    assert result.verdict == "pass", result.errors
    values = {m.name: m.value for m in result.metrics}
    assert values["quality.vbench.imaging_quality"] == pytest.approx(0.05)  # mean of clips 0 and 1
    assert values["quality.clip"] == pytest.approx(0.05)
    assert result.info["scorer"] == "cpu"
    assert fake_scorer["score"][0] == ("scored_0.mp4", "a cat", ("imaging_quality", "clip_score"), "cpu")
    assert fake_scorer["close"] == ["cpu"]


def test_scored_metric_fails_on_bound(tmp_path, fake_scorer):
    spec = video_spec(perf_spec={"quality.vbench.imaging_quality": {"low": 0.5}})
    result = harness.run(spec, output_dir=tmp_path)
    assert result.verdict == "fail" and result.exit_code == 1


def test_mp4_encode_decode(tmp_path):
    pytest.importorskip("av")
    from models.tt_dit.perf import video

    # Smooth colour gradients that move: per-pixel noise would lose its colour to 4:2:0 chroma subsampling.
    y, x = np.mgrid[0:32, 0:48]
    clip = np.stack(
        [np.stack([(x * 5 + t * 4) % 256, (y * 7) % 256, ((x + y) * 3 + t * 8) % 256], -1) for t in range(6)]
    ).astype(np.uint8)
    path = tmp_path / "clip.mp4"
    video.write_video(clip, path, fps=16, crf=0, preset="ultrafast")
    decoded = video.read_video(path)
    assert decoded.shape == clip.shape and decoded.dtype == np.uint8
    assert metrics.psnr_uint8(clip, decoded) > 25  # yuv420p chroma subsampling bounds the round trip
