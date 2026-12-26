# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
from PIL import Image

from models.tt_dit.pipelines.wan.pipeline_wan_i2v import WanPipelineI2V
from models.tt_dit.pipelines.wan.policy import WAN_RESOLUTIONS_480P, WAN_RESOLUTIONS_720P


@pytest.fixture
def pipeline():
    # Size selection only needs the configured resolutions and frame count.
    pipeline = WanPipelineI2V.__new__(WanPipelineI2V)
    pipeline._num_frames = 81
    return pipeline


@pytest.mark.parametrize("size", WAN_RESOLUTIONS_720P + WAN_RESOLUTIONS_480P)
def test_resolve_size_prefers_closest_aspect_ratio(pipeline, size):
    pipeline._resolutions = WAN_RESOLUTIONS_720P + WAN_RESOLUTIONS_480P

    assert pipeline._resolve_size(None, None, Image.new("RGB", size)) == size


def test_resolve_size_breaks_aspect_ratio_ties_by_default_area(pipeline):
    pipeline._resolutions = ((720, 1280), (640, 360), (1280, 720))

    assert pipeline._resolve_size(None, None, Image.new("RGB", (320, 180))) == (1280, 720)
