# SPDX-License-Identifier: MIT
"""CPU checks of t808's copy of the published H3 x2 latent upscaler (no device).

Run by exact id with the tree's Python environment and the task folder on PYTHONPATH (the tree's pytest.ini sets
--import-mode=importlib, which does not put the test's folder on sys.path), e.g.
  PYTHONPATH=tt-project/t808 python -m pytest -p no:cacheprovider \
    tt-project/t808/test_h3_latent_upscaler.py::test_real_weights_double_height_and_width
T808_WEIGHTS: the .safetensors file. T808_LATENT: a saved low-res latent (.npy, (1, 24, T, 24, 42), normalized);
T808_TEST_FRAMES: how many of its frames the weights test runs (default 6; 0 = all, minutes on a CPU).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from h3_latent_upscaler import CHUNK, H3LatentUpscaler, load_upscaler

WEIGHTS = os.environ.get(
    "T808_WEIGHTS",
    "/home/smarton/fasth3/data/t808/weights/minimax_h3_latent_upscaler_3d_conv_v1/"
    "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
)


class _ResizeOnly(H3LatentUpscaler):
    """The chunking around a segment pass that only resizes: its own layers are not built."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)

    def forward_segment(self, x, scale):
        size = (x.shape[2], round(x.shape[3] * scale), round(x.shape[4] * scale))
        return F.interpolate(x, size=size, mode="trilinear", align_corners=False)


@pytest.mark.parametrize("frames", [CHUNK, CHUNK + 2, 47, 72])
def test_chunks_cover_every_frame_once(frames):
    """A per-frame segment pass must come out of the chunking unchanged: 47 and 72 are the 6 s and 10 s clips."""
    x = torch.randn(1, 24, frames, 6, 10)
    out = _ResizeOnly()(x)
    assert out.shape == (1, 24, frames, 12, 20)
    torch.testing.assert_close(out, F.interpolate(x, size=(frames, 12, 20), mode="trilinear"), atol=1e-5, rtol=0)


def test_real_weights_double_height_and_width():
    """The published weights load strictly and take a low-res latent from 24x42 to 48x84."""
    if not os.path.exists(WEIGHTS):
        pytest.skip(f"no weights at {WEIGHTS}")
    model = load_upscaler(WEIGHTS)
    path = os.environ.get("T808_LATENT")
    x = torch.from_numpy(np.load(path)).float() if path else torch.randn(1, 24, 6, 24, 42)
    keep = int(os.environ.get("T808_TEST_FRAMES", "6"))
    x = x[:, :, :keep] if keep else x
    assert x.shape[1:2] + x.shape[3:] == (24, 24, 42)
    out = model(x)
    assert out.shape == (1, 24, x.shape[2], 48, 84)
    assert torch.isfinite(out).all()
    if path:
        # a real latent keeps its picture and its scale: the output averaged back to 24x42 follows the input (a
        # learned upscaler rewrites detail, so not closely), and it is as spread out as the input. Fed in the
        # wrong latent space the network gives PCC 0.13 and 6.7 times the input's spread.
        back = F.avg_pool3d(out, (1, 2, 2))
        pcc = torch.corrcoef(torch.stack([back.flatten(), x.flatten()]))[0, 1].item()
        ratio = (out.std() / x.std()).item()
        assert pcc > 0.7 and 1 / 1.5 < ratio < 1.5, (pcc, ratio)
