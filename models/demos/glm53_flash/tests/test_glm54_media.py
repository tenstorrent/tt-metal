# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media module (multimodal/media.py): preprocessing against HF's processor and the stored value on host;
encode against the 6144 tower on one chip."""

import pickle
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

from models.demos.glm53_flash.multimodal import format as media_format
from models.demos.glm53_flash.multimodal.media import MAX_PATCHES, GLM54Media, _stub_rows
from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID, MERGE_TOKENS

HF_CONFIG = {"hidden_size": 6144}


def _image(height, width, mode="RGB"):
    pixels = np.random.default_rng(height * width).integers(0, 256, (height, width, 4), dtype=np.uint8)
    return Image.fromarray(pixels, "RGBA").convert(mode)


@pytest.mark.parametrize(
    "size, mode",
    [((448, 448), "RGB"), ((333, 517), "RGBA"), ((60, 100), "L"), ((20, 20), "RGB"), ((1080, 1920), "RGB")],
)
def test_prepare_matches_hf(size, mode):
    """pixel_values, the grid and the token count are the processor's with its token budget bound to the tower's cap:
    padding, upscaling, non-RGB modes and an image scaled down to the cap included."""
    media, image = GLM54Media(HF_CONFIG), _image(*size, mode)
    want = Glm5NextImageProcessor(max_image_tokens=MAX_PATCHES // MERGE_TOKENS)(images=[image], return_tensors="pt")
    item = media.prepare_image(image)
    pixel_values, grid = media.pixel_values(item)
    assert torch.equal(pixel_values, want["pixel_values"]) and torch.equal(grid, want["image_grid_thw"])
    assert item.n_patches <= MAX_PATCHES
    assert media.expansion(item) == [(IMAGE_TOKEN_ID, int(grid.prod()) // 4)]


def test_prepare_imports_no_ttnn():
    code = (
        "import sys; from PIL import Image; from models.demos.glm53_flash.multimodal.media import GLM54Media; "
        "GLM54Media({'hidden_size': 6144}).prepare_image(Image.new('RGB', (64, 64))); assert 'ttnn' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_stub_encode_writes_a_value_prefill_reads(expect_error):
    media = GLM54Media(HF_CONFIG)
    item = pickle.loads(pickle.dumps(media.prepare_image(_image(448, 448))))  # the service sends items to a worker
    media.load(None, None, "image", {"stub_embeddings": True})
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    with expect_error(ValueError, "C-contiguous"):
        media.encode([item], [buf[:-1]])
    assert not any(buf)
    media.encode([item], [buf])
    assert media_format.Header.read(buf).kind == "image"
    assert np.array_equal(media_format.embeddings(buf, 6144), _stub_rows(item, 6144))


def test_a_failed_load_frees_the_tower(monkeypatch, expect_error):
    from models.demos.glm53_flash.tt import multimodal, vision

    released = []
    monkeypatch.setattr(vision, "synthetic_vision_weights", lambda cfg, seed: None)
    monkeypatch.setattr(vision, "TtVisionTower", lambda mesh_device, cfg, weights: "tower")
    monkeypatch.setattr(multimodal, "_tower_call", Mock(side_effect=RuntimeError("warm-up")))
    monkeypatch.setattr(multimodal, "release_vision_tower", released.append)
    media = GLM54Media(HF_CONFIG)
    with expect_error(RuntimeError, "warm-up"):
        media.load(object(), None, "image", {})
    assert released == ["tower"] and media._tower is None


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_encode_matches_the_tower(mesh_device):
    """encode's stored rows are the 6144 tower's output on the item's pixel_values, bit for bit, and encode compiles
    no program that load did not."""
    from models.demos.glm53_flash.tt.multimodal import _tower_call, release_vision_tower, vision_pad_patches
    from models.demos.glm53_flash.tt.vision import GLM53VisionConfig, TtVisionTower, synthetic_vision_weights

    media = GLM54Media(HF_CONFIG)
    media.load(mesh_device, None, "image", {})
    programs = mesh_device.num_program_cache_entries()
    item = media.prepare_image(_image(1080, 1920))  # scaled to the cap
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    media.encode([item], [buf])
    encoded = mesh_device.num_program_cache_entries()
    media.close()
    assert encoded == programs, "encode compiled a program that load did not"

    cfg = GLM53VisionConfig(out_hidden_size=6144)
    tower = TtVisionTower(mesh_device, cfg, synthetic_vision_weights(cfg, seed=0))
    (want,) = _tower_call(tower, *media.pixel_values(item), pad_to=vision_pad_patches(item.n_patches))
    release_vision_tower(tower)
    want = want.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(media_format.embeddings(buf, 6144), want)
