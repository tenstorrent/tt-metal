# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The on-device VBench / CLIP-score port against its CPU references.

``test_scores_match_cpu_vbench`` scores real Wan2.2 clips end to end on the device and with VBench
itself on the CPU, and requires every metric to agree within ``SCORE_TOLERANCE``. It runs at each
resolution a model gates on with the device scorer: 480p (Wan2.2 on QuietBox) and 720p (Wan2.2 on
Galaxy), since every resolution compiles its own kernels and slicing. The other tests check each ported
model's output against the CPU torch model by PCC (plus model-specific error bounds) on the 480p clip, so
a regression points at a model. Their thresholds sit below the measured bf16 values with some margin:

    dino 0.99994  clip image 0.99976  clip text 0.99998  raft flow 0.9998  amt 0.999996  musiq 0.9993

The clip (media/vbench_wan22_t2v_33f.mp4) is the first 33 frames of a Wan2.2 T2V 480p render, cut with
``ffmpeg -frames:v 33 -c copy`` so its frames are bit-identical to the render the thresholds were
measured on: re-encoding moves RAFT's flow PCC by more than its margin. The 720p clip
(media/vbench_wan22_t2v_720p_17f.mp4) is the first 17 frames of a Wan2.2 T2V 720p render from the
quad-Galaxy perf job, re-encoded (CRF 34) to fit the repository's file size limit; only the score
comparison uses it, and both sides score the same file. VBENCH_TT_TEST_VIDEO replaces both clips with
one (and VBENCH_TT_TEST_PROMPT sets the CLIP score's prompt). The port is validated on Blackhole only.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("vbench")

from models.common.utility_functions import is_blackhole  # noqa: E402
from models.tt_dit.vbench_tt.scorer import (  # noqa: E402
    METRICS,
    SCORE_TOLERANCE,
    VBENCH_METRICS,
    Scorer,
    TorchModels,
    Video,
)
from models.tt_dit.vbench_tt.tt.common import pcc, relative_rmse  # noqa: E402

pytestmark = pytest.mark.skipif(not is_blackhole(), reason="The VBench device port is validated on Blackhole only")

MEDIA = Path(__file__).parent / "media"
DEFAULT_VIDEO = MEDIA / "vbench_wan22_t2v_33f.mp4"
# The score comparison runs at every resolution a model gates on with the device scorer.
SCORE_CLIPS = {"480p": DEFAULT_VIDEO, "720p": MEDIA / "vbench_wan22_t2v_720p_17f.mp4"}
DEFAULT_PROMPT = (
    "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage."
)


def _score_clips():
    override = os.environ.get("VBENCH_TT_TEST_VIDEO")
    return {"custom": Path(override)} if override else SCORE_CLIPS


@pytest.fixture(scope="module")
def video_path():
    path = Path(os.environ.get("VBENCH_TT_TEST_VIDEO", DEFAULT_VIDEO))
    assert path.exists(), f"No test clip at {path}"
    return path


@pytest.fixture(scope="module")
def video(video_path):
    return Video(str(video_path))


@pytest.fixture(scope="module")
def cpu():
    return TorchModels()


@pytest.fixture(scope="module")
def tt():
    from models.tt_dit.vbench_tt.tt.models import TTModels

    models = TTModels()
    yield models
    models.close()


@pytest.mark.parametrize("clip", list(_score_clips()))
def test_scores_match_cpu_vbench(clip, cpu, tt):
    """Every metric on the device within SCORE_TOLERANCE of VBench's own CPU scoring of the clip."""
    from models.tt_dit.utils.vbench import score_vbench

    video_path = _score_clips()[clip]
    assert video_path.exists(), f"No test clip at {video_path}"

    prompt = os.environ.get("VBENCH_TT_TEST_PROMPT", DEFAULT_PROMPT)
    reference = score_vbench(str(video_path), prompt=prompt, dimensions=list(VBENCH_METRICS))
    reference.update(
        Scorer(cpu).score(video_path, prompt=prompt, dimensions=[m for m in METRICS if m not in reference])
    )
    scores = Scorer(tt).score(video_path, prompt=prompt, dimensions=list(METRICS))

    report = "\n".join(
        f"{m:24} cpu {reference[m]:9.5f}  tt {scores[m]:9.5f}  |diff| {abs(scores[m] - reference[m]):.5f} "
        f"(tolerance {SCORE_TOLERANCE[m]})"
        for m in METRICS
    )
    print(report)
    failed = [m for m in METRICS if abs(scores[m] - reference[m]) > SCORE_TOLERANCE[m]]
    assert not failed, f"Device scores outside tolerance for {failed}:\n{report}"


@torch.no_grad()
def test_dino(video, cpu, tt):
    from vbench.utils import dino_transform

    x = dino_transform(224)(video.decord_frames)
    ref, out = cpu.dino(x), tt.dino(x)
    assert pcc(ref, out) > 0.9998
    assert torch.nn.functional.cosine_similarity(ref, out).min() > 0.999


@torch.no_grad()
def test_clip_vbench(video, cpu, tt):
    from vbench.utils import clip_transform

    x = clip_transform(224)(video.decord_frames)
    ref, out = cpu.clip_vbench(x), tt.clip_vbench(x)
    assert pcc(ref, out) > 0.9995
    assert torch.nn.functional.cosine_similarity(ref, out).min() > 0.999


@torch.no_grad()
def test_open_clip(video, cpu, tt):
    import open_clip
    from vbench.utils import clip_transform

    x = clip_transform(224)(video.decord_frames[:8])
    assert pcc(cpu.open_clip_image(x), tt.open_clip_image(x)) > 0.9995
    tokens = open_clip.tokenize(["a yellow labrador on a sandy beach at sunset"])
    assert pcc(cpu.open_clip_text(tokens), tt.open_clip_text(tokens)) > 0.9998


@torch.no_grad()
def test_raft(video, cpu, tt):
    frames = [torch.from_numpy(f.astype(np.uint8)).permute(2, 0, 1).float() for f in video.cv2_frames[::2][:5]]
    im1, im2 = torch.stack(frames[:4]), torch.stack(frames[1:5])
    ref, out = cpu.raft(im1, im2), tt.raft(im1, im2)
    assert pcc(ref, out) > 0.999

    def top_magnitude(flow):  # dynamic_degree thresholds the mean of the top 5% flow magnitudes
        mag = flow.norm(dim=0).flatten()
        return mag.sort(descending=True)[0][: max(1, mag.numel() // 20)].mean()

    for r, o in zip(ref, out):
        assert abs(top_magnitude(o) - top_magnitude(r)) <= 0.02 * top_magnitude(r) + 0.05


@torch.no_grad()
def test_amt(video, cpu, tt):
    from vbench.third_party.amt.utils.utils import img2tensor

    frames = [img2tensor(f) for f in video.cv2_frames[0::2][:5]]
    in0, in1 = torch.cat(frames[:4]), torch.cat(frames[1:5])
    embt = torch.tensor(0.5).view(1, 1, 1, 1)
    ref, out = cpu.amt(in0, in1, embt), tt.amt(in0, in1, embt)
    assert pcc(ref, out) > 0.9999
    assert relative_rmse(ref, out) < 0.02


@torch.no_grad()
def test_musiq(video, cpu, tt):
    from vbench.imaging_quality import transform

    frames = transform(video.decord_frames, "longer")[:16]
    ref, out = cpu.musiq(frames), tt.musiq(frames)
    assert pcc(ref, out) > 0.998
    assert ((out - ref).abs() / ref.abs()).max() < 0.01
    # imaging_quality is the mean frame score / 100; its tolerance is 0.002 per clip.
    assert abs(out.mean() - ref.mean()) / 100 < 0.002
