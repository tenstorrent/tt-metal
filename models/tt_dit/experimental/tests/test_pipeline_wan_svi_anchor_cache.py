# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import torch
from PIL import Image

from models.tt_dit.experimental.pipelines import pipeline_wan_svi as svi


def test_anchor_cache_with_recycled_image_id(monkeypatch):
    encoded_anchors = []

    def encode_anchor(self, *, image_prompt, **kwargs):
        red = image_prompt[0].image.getpixel((0, 0))[0]
        encoded_anchors.append(red)
        return None, torch.full((1, 20, 2, 1, 1), float(red))

    def call_pipeline(self):
        return self.prepare_latents(batch_size=1, image_prompt=None)

    monkeypatch.setattr(svi.WanPipelineI2VLora, "__call__", call_pipeline)
    monkeypatch.setattr(svi.WanPipelineI2VLora, "prepare_latents", encode_anchor)
    monkeypatch.setattr(svi.WanPipeline, "prepare_latents", lambda self, **kwargs: (None, None))
    # Simulate ID reuse without depending on the Python allocator.
    monkeypatch.setattr(svi, "id", lambda image: 1, raising=False)

    pipeline = svi.WanPipelineSVI.__new__(svi.WanPipelineSVI)
    pipeline._anchor_latents_cache = None

    first_anchor = Image.new("RGB", (1, 1), (10, 0, 0))
    _, first = pipeline(anchor_image=first_anchor)
    _, repeated = pipeline(anchor_image=first_anchor)
    del first_anchor
    _, second = pipeline(anchor_image=Image.new("RGB", (1, 1), (200, 0, 0)))

    assert first[0, 4, 0, 0, 0].item() == 10
    assert repeated[0, 4, 0, 0, 0].item() == 10
    assert second[0, 4, 0, 0, 0].item() == 200
    assert encoded_anchors == [10, 200]
