# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Parity of the on-device VBench / CLIP-score models against their CPU torch references.

Runs each ported model on real frames from a Wan2.2 clip and checks PCC (plus model-specific error
bounds) against the CPU reference. Thresholds sit below the measured bf16 values with some margin:

    dino 0.99994  clip image 0.99976  clip text 0.99998  raft flow 0.9998  amt 0.999996  musiq 0.9993

The clip defaults to the Wan2.2 CPU reference bundle; override with VBENCH_TT_TEST_VIDEO.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("vbench")

from models.tt_dit.vbench_tt.scorer import TorchModels, Video  # noqa: E402
from models.tt_dit.vbench_tt.tt.common import pcc, relative_rmse  # noqa: E402

DEFAULT_VIDEO = Path("generated/wan2_2_cpu_reference/bundle_t2v/p0_s42.mp4")


@pytest.fixture(scope="module")
def video():
    path = Path(os.environ.get("VBENCH_TT_TEST_VIDEO", DEFAULT_VIDEO))
    if not path.exists():
        pytest.skip(f"No test clip at {path}; set VBENCH_TT_TEST_VIDEO")
    return Video(str(path))


@pytest.fixture(scope="module")
def cpu():
    return TorchModels()


@pytest.fixture(scope="module")
def tt():
    from models.tt_dit.vbench_tt.tt.models import TTModels

    models = TTModels()
    yield models
    models.close()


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
