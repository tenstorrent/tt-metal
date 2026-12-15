# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the perf harness's drift metrics, artifact detectors, evaluation timer and
`rescore`, on synthetic clips. No device and no network: LPIPS is replaced by a stand-in."""

from __future__ import annotations

import json

import numpy as np
import pytest

from models.tt_dit.perf import harness, metrics
from models.tt_dit.perf import video_metrics as vm
from models.tt_dit.tests.unit.test_model_perf_harness import make_spec

cv2 = pytest.importorskip("cv2")


def gradient_clip(frames: int = 9, size: int = 64, step: int = 2) -> np.ndarray:
    """A smooth colour gradient sliding `step` px per frame: natural-looking motion with no edges."""
    y, x = np.mgrid[0:size, 0:size]
    return np.stack(
        [np.stack([(x + t * step) * 3 % 256, y * 3 % 256, (x + y) * 2 % 256], -1) for t in range(frames)]
    ).astype(np.uint8)


def test_pcc_and_psnr_are_exact_past_32_bits():
    # 300 x 300 x 3 bright pixels: the sums of squares overflow 32-bit accumulators.
    rng = np.random.default_rng(0)
    a = rng.integers(200, 256, (2, 300, 300, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + rng.integers(-20, 21, a.shape), 0, 255).astype(np.uint8)
    assert vm.pcc_uint8(a, b) == pytest.approx(metrics.pcc(a, b), rel=1e-9)
    mse = vm.mse_per_frame(a, b)
    assert float(vm.psnr_from_mse(mse.mean())) == pytest.approx(metrics.psnr_uint8(a, b), rel=1e-12)
    assert np.isinf(vm.psnr_per_frame(a, a)).all()


def test_ssim():
    clip = gradient_clip()
    y = vm.luma(clip)
    assert vm.ssim_per_frame(y, y) == pytest.approx(np.ones(len(y)))
    noisy = y + np.random.default_rng(0).normal(0, 20, y.shape).astype(np.float32)
    assert (vm.ssim_per_frame(y, noisy) < 0.9).all()
    tiny = y[:, :8, :8]  # smaller than the window: no border to drop, and no NaN
    assert np.isfinite(vm.ssim_per_frame(tiny, tiny + 1)).all()


def test_temporal_metrics():
    y = vm.luma(gradient_clip())
    assert vm.temporal_drift(y, y) == 0.0
    still = np.repeat(y[:1], len(y), axis=0)
    assert vm.temporal_drift(y, still) > 1
    assert vm.flicker(still) == 0.0
    jitter = y.copy()
    jitter[1::2] += 30  # every other frame brighter
    assert vm.flicker(jitter) > 10 * max(vm.flicker(y), 1e-3)
    assert vm.frozen_fraction(still) == 1.0 and vm.frozen_fraction(y) == 0.0


def test_seams_and_sharpness():
    y = vm.luma(gradient_clip())
    assert vm.spatial_seam(y) == pytest.approx(1.0, abs=0.2)
    seamed = y.copy()
    seamed[:, :, 16::16] += 40  # a bright line on every 16 px grid column
    assert vm.spatial_seam(seamed) > 1.5
    # Frame levels jump into frames 1, 5, 9, ...: across each boundary of the VAE's 4-frame groups.
    steps = np.cumsum(np.where(np.arange(16) % 4 == 1, 20.0, 1.0))
    stepped = np.stack([np.full((16, 16), level, np.float32) for level in steps])
    assert vm.temporal_seam(stepped) > 5
    blurred = np.stack([cv2.GaussianBlur(frame, (7, 7), 2) for frame in y])
    noisy = y + np.random.default_rng(0).normal(0, 10, y.shape).astype(np.float32)
    assert vm.sharpness(blurred) < vm.sharpness(y) < vm.sharpness(noisy)


def test_blank_and_seed_similarity():
    y = vm.luma(gradient_clip())
    assert vm.blank_fraction(np.zeros_like(y)) == 1.0
    assert vm.blank_fraction(y) == 0.0
    dark = y.copy()
    dark[:, :40] = 0  # 62% black, as a dark stage scene is: not blank
    assert vm.blank_fraction(dark) == 0.0
    assert vm.seed_similarity([y, y.copy()]) == pytest.approx(1.0)
    other = vm.luma(gradient_clip(step=5))[:, ::-1]
    assert vm.seed_similarity([y, other]) < 0.9
    assert vm.seed_similarity([y]) is None


def fake_lpips(reference: np.ndarray, test: np.ndarray) -> np.ndarray:
    return np.abs(reference.astype(float) - test).mean(axis=(1, 2, 3)) / 255


def test_clip_comparison_identity_and_opt_in(monkeypatch):
    monkeypatch.setitem(metrics.LEARNED_DRIFT, "quality.lpips", (fake_lpips, -1))
    clip = gradient_clip()
    same = metrics.clip_comparison([clip], [clip.copy()])
    assert "quality.lpips" not in same  # a network metric runs only when asked for
    assert same["quality.psnr"] == same["quality.psnr_worst"] == float("inf")
    assert same["quality.ssim"] == pytest.approx(1.0) and same["quality.ssim_worst"] == pytest.approx(1.0)
    assert same["quality.temporal_drift"] == 0.0
    for name in metrics.ARTIFACT_RATIOS:
        assert same[name] == pytest.approx(1.0)

    changed = clip.copy()
    changed[4] = 255 - changed[4]  # one bad frame
    values = metrics.clip_comparison([clip], [changed], requested={"quality.lpips_worst": {}})
    assert values["quality.lpips"] == pytest.approx(fake_lpips(clip, changed).mean())
    assert values["quality.lpips_worst"] == pytest.approx(fake_lpips(clip[4:5], changed[4:5])[0])
    assert values["quality.psnr_worst"] < values["quality.psnr"] < float("inf")


def test_eval_timer_counts_nested_time_once():
    timer = metrics.EvalTimer()
    with timer("outer"):
        with timer("inner"):
            sum(range(200_000))
    assert set(timer.seconds) == {"outer", "inner"}
    rounded = timer.rounded()
    assert rounded["total"] == pytest.approx(timer.seconds["outer"] + timer.seconds["inner"], abs=2e-3)
    assert timer.seconds["outer"] < timer.seconds["inner"]


def video_spec(metric_names: list[str], **changes):
    data = {
        "model_component": {"name": "video"},
        "input_spec": {"case": "two", "seeds": [0, 1]},
        "output_spec": {"kind": "video", "save": True, "metrics": metric_names},
        "perf_spec": {},
    }
    data.update(changes)
    return make_spec(**data)


def test_run_reports_eval_timings_and_rescore_adds_metrics(tmp_path, monkeypatch):
    pytest.importorskip("av")
    monkeypatch.setitem(metrics.LEARNED_DRIFT, "quality.lpips", (fake_lpips, -1))
    test = video_spec(["sanity.std"])
    reference = video_spec(["sanity.std"], accuracy_mode={"name": "ref"})
    result = harness.run(
        test, reference, {"quality.psnr": {"gate": "report"}}, rerun_reference=True, output_dir=tmp_path
    )
    assert result.verdict == "pass", result.errors
    timings = json.loads((tmp_path / "result.json").read_text())["eval_timings_s"]
    assert {"sanity.std", "quality.psnr", "roundtrip", "total"} <= set(timings)
    before = {(m.name, m.side): m.value for m in result.metrics}
    assert ("artifact.flicker", "test") not in before and ("quality.lpips", "comparison") not in before

    # Later the specs ask for more; rescore adds it from the saved clips, keeping what the run measured.
    wider = video_spec(["sanity.std", "artifact.*"])
    rescored = harness.rescore(tmp_path, wider, reference, {"quality.lpips": {"gate": "report"}})
    assert rescored.verdict == "pass", rescored.errors
    after = {(m.name, m.side): m.value for m in rescored.metrics}
    assert all(after[key] == value for key, value in before.items())
    assert ("artifact.flicker", "test") in after and ("quality.lpips", "comparison") in after
    assert ("quality.ssim", "comparison") in after
    written = json.loads((tmp_path / "result.json").read_text())
    assert "quality.lpips" in written["rescored"]["metrics"] and "total" in written["rescore_eval_timings_s"]

    overwritten = harness.rescore(tmp_path, wider, reference, {"quality.lpips": {"gate": "report"}}, overwrite=True)
    values = {(m.name, m.side): m.value for m in overwritten.metrics}
    assert values[("sanity.std", "test")] != before[("sanity.std", "test")]  # now from the encoded clips


def test_rescore_needs_saved_clips(tmp_path):
    spec = video_spec(["sanity.std"], output_spec={"kind": "video", "save": False, "metrics": ["sanity.std"]})
    assert harness.run(spec, output_dir=tmp_path).verdict == "pass"
    result = harness.rescore(tmp_path, spec)
    assert result.verdict == "error" and "saved no clips" in result.errors[-1]
