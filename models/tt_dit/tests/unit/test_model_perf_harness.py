# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the perf harness: spec loading, bounds, metrics, the reference cache, run() and
the command line. A fake CPU runner stands in for a model, so no device is needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from models.tt_dit.perf import bounds, harness, metrics
from models.tt_dit.perf import runner as runners
from models.tt_dit.perf.output import Output
from models.tt_dit.perf.spec import (
    SPECS_ROOT,
    ReferenceBasedModelPerfSpec,
    ReferenceFreeModelPerfSpec,
    SpecError,
    load_machines,
    load_perf_spec,
)
from models.tt_dit.tools import model_perf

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
    with expect_error(metrics.MetricError, "unknown metrics"):
        metrics.reference_free(make_spec(output_spec={"kind": "video", "metrics": ["quality.nope"]}), out)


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
        metrics.scored_dimensions(video_spec(["quality.vbench.scene"]))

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
        model_perf.main(["--test_config", str(good), "--score_run", str(tmp_path)])


# ----------------------------------------------------------------------------- scored metrics


@runners.register("fake", "video")
class FakeVideoRunner(runners.Runner):
    """Four random 5-frame clips at 32x32, with a prompt, like a video pipeline."""

    TORCH_ACCURACY_KEYS = frozenset()
    INPUT_KEYS = frozenset({"seeds", "prompt"})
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

    def score_clip(path, *, prompt, dimensions, backend, info=None):
        calls["score"].append((Path(path).name, prompt, tuple(dimensions), backend))
        index = int(Path(path).stem.split("_")[-1])
        # As the scorer: a prompt-suite dimension scores only clips made from its prompts.
        suite = [d for d in dimensions if d in scorer.PROMPT_SUITE_METRICS]
        kept = [d for d in dimensions if d not in suite or (info and d in info["dimension"])]
        return {dim: index / 10 for dim in kept}

    monkeypatch.setattr(scorer, "score_clip", score_clip)
    monkeypatch.setattr(scorer, "close_scorer", lambda backend: calls["close"].append(backend))
    monkeypatch.delenv("VBENCH_SCORER", raising=False)
    return calls


def video_spec(**changes) -> ReferenceFreeModelPerfSpec:
    data = {
        "model_component": {"name": "video"},
        "input_spec": {"case": "two", "seeds": [0, 1]},
        "output_spec": {"kind": "video", "save": False, "metrics": ["quality.vbench.*", "quality.clip"]},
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
    assert not (tmp_path / harness.PENDING_SCORES).exists()


def test_run_defers_device_scoring_then_finishes(tmp_path, fake_scorer, monkeypatch):
    from models.tt_dit.perf import machine

    monkeypatch.setenv("VBENCH_SCORER", "tt")
    monkeypatch.setattr(machine, "is_multihost", lambda: True)
    result = harness.run(video_spec(), output_dir=tmp_path)
    assert result.verdict == "pending" and result.exit_code == 0, result.errors
    assert fake_scorer["score"] == []
    assert "quality.clip" not in {m.name for m in result.metrics}
    assert (tmp_path / harness.PENDING_SCORES).is_file()
    assert json.loads((tmp_path / "result.json").read_text())["verdict"] == "pending"

    monkeypatch.setattr(machine, "is_multihost", lambda: False)
    assert model_perf.main(["--score_run", str(tmp_path)]) == 0
    written = json.loads((tmp_path / "result.json").read_text())
    assert written["verdict"] == "pass"
    statuses = {m["name"]: m["status"] for m in written["metrics"]}
    assert statuses["quality.vbench.imaging_quality"] == "pass" and statuses["quality.clip"] == "pass"
    assert statuses["time.total_s"] == "unbounded"  # the run's own metrics are kept
    assert "pending_scoring" not in written and "scored_after_run" in written
    assert {call[3] for call in fake_scorer["score"]} == {"tt"}
    assert not (tmp_path / harness.PENDING_SCORES).exists()
    assert model_perf.main(["--score_run", str(tmp_path)]) == 2  # nothing left to score


def test_finish_scoring_fails_on_bound(tmp_path, fake_scorer, monkeypatch):
    monkeypatch.setenv("VBENCH_SCORER", "tt")
    spec = video_spec(perf_spec={"quality.vbench.imaging_quality": {"low": 0.5}})
    assert harness.run(spec, mesh_device=object(), output_dir=tmp_path).verdict == "pending"
    finished = harness.finish_scoring(tmp_path)
    assert finished.verdict == "fail" and finished.exit_code == 1


def test_video_roundtrip_in_process(tmp_path):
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


def test_score_averages_prompt_suite_dimensions_over_their_prompts(tmp_path, fake_scorer, monkeypatch):
    """Each VBench prompt-suite dimension averages only the clips made from its prompts; a dimension no
    clip scores is left out, and the paired embedding metrics compare clip i with reference clip i."""
    import torch

    from models.tt_dit.vbench_tt import scorer

    class FakeEmbedder:
        def embed(self, path):
            index = int(Path(path).stem.split("_")[-1])
            angle = 0.1 * index if "scored" in Path(path).name else 0.0
            vector = torch.tensor([np.cos(angle), np.sin(angle)])
            return {"viclip": vector, "clip": torch.stack([vector, torch.tensor([1.0, 0.0])])}

    monkeypatch.setattr(scorer, "get_scorer", lambda backend: FakeEmbedder())
    clips = [tmp_path / f"scored_{i}.mp4" for i in range(3)]
    references = [tmp_path / f"clip_{i}.mp4" for i in range(3)]
    info = [
        {"prompt_en": "a red bicycle", "dimension": ["color"]},
        {"prompt_en": "a person", "dimension": ["object_class"]},
        {"prompt_en": "a blue car", "dimension": ["color"]},
    ]
    per_clip = []
    values = metrics.score(
        clips,
        ["long a", "long b", "long c"],
        ["imaging_quality", "color", "object_class", "human_action"],
        "cpu",
        info,
        per_clip,
        references,
    )
    assert values["quality.vbench.imaging_quality"] == pytest.approx(0.1)  # (0 + 0.1 + 0.2) / 3
    assert values["quality.vbench.color"] == pytest.approx(0.1)  # clips 0 and 2
    assert values["quality.vbench.object_class"] == pytest.approx(0.1)  # clip 1
    assert "quality.vbench.human_action" not in values
    assert values["quality.viclip_cos"] == pytest.approx(np.mean(np.cos([0.0, 0.1, 0.2])))
    assert values["quality.viclip_cos_worst"] == pytest.approx(np.cos(0.2))
    assert values["quality.clip_cos"] == pytest.approx(np.mean([*np.cos([0.0, 0.1, 0.2]), 1, 1, 1]))
    assert values["quality.clip_cos_worst"] == pytest.approx(np.cos(0.2))
    assert [c.get("color") for c in per_clip] == [0.0, None, 0.2]
    assert per_clip[2]["viclip_cos"] == pytest.approx(np.cos(0.2))


def test_rescore_keeps_per_clip_scores(tmp_path, fake_scorer):
    """A rescore that scores a new dimension adds it to each clip's recorded scores, keeping the rest."""
    saved = {"kind": "video", "save": True, "metrics": ["quality.vbench.imaging_quality"]}
    inputs = {"case": "two", "seeds": [0, 1], "prompt": "a cat"}  # rescore reads the prompt from the config
    first = harness.run(video_spec(input_spec=inputs, output_spec=saved, perf_spec={}), output_dir=tmp_path)
    assert first.verdict == "pass", first.errors
    assert [c["imaging_quality"] for c in first.info["per_clip_scores"]] == [0.0, 0.1]
    wider = video_spec(
        input_spec=inputs,
        output_spec={**saved, "metrics": ["quality.vbench.imaging_quality", "quality.vbench.motion_smoothness"]},
        perf_spec={},
    )
    rescored = harness.rescore(tmp_path, wider)
    assert rescored.verdict == "pass", rescored.errors
    per_clip = rescored.info["per_clip_scores"]
    assert [c["imaging_quality"] for c in per_clip] == [0.0, 0.1]  # kept from the run
    assert [c["motion_smoothness"] for c in per_clip] == [0.0, 0.1]  # added by the rescore
