# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 media module (multimodal/media.py): preprocessing against HF's processor, the stored value and the tower
load builds on host; encode against the 6144 tower on one chip, on synthetic weights and, with $GLM54_HF_MODEL, on
GLM-5.4's checkpoint."""

import json
import os
import pickle
import subprocess
import sys
import weakref
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

from models.demos.glm53_flash.multimodal import format as media_format
from models.demos.glm53_flash.multimodal.media import CALL_PATCHES, TOWER_KW, GLM54Media, _pad_to, _stub_rows
from models.demos.glm53_flash.tt.mm_inputs import IMAGE_TOKEN_ID

HF_CONFIG = {"hidden_size": 6144}
GLM54_ENV = "GLM54_HF_MODEL"  # GLM-5.4's checkpoint directory


def _image(height, width, mode="RGB"):
    pixels = np.random.default_rng(height * width).integers(0, 256, (height, width, 4), dtype=np.uint8)
    return Image.fromarray(pixels, "RGBA").convert(mode)


@pytest.mark.parametrize(
    "size, mode",
    [((448, 448), "RGB"), ((333, 517), "RGBA"), ((60, 100), "L"), ((20, 20), "RGB"), ((2520, 2800), "RGB")],
)
def test_prepare_matches_hf(size, mode):
    """pixel_values, the grid and the token count are the processor's: padding, upscaling, non-RGB modes and an image
    scaled down to the processor's 8000 tokens included."""
    media, image = GLM54Media(HF_CONFIG), _image(*size, mode)
    want = Glm5NextImageProcessor()(images=[image], return_tensors="pt")
    item = media.prepare_image(image)
    pixel_values, grid = media.pixel_values(item)
    assert torch.equal(pixel_values, want["pixel_values"]) and torch.equal(grid, want["image_grid_thw"])
    assert item.n_patches <= CALL_PATCHES[-1]
    assert media.expansion(item) == [(IMAGE_TOKEN_ID, int(grid.prod()) // 4)]
    assert media.position_grid(item) == [(1, int(grid[0, 1]) // 2, int(grid[0, 2]) // 2)]


def test_refuses_another_hidden_size(expect_error):
    with expect_error(ValueError, "hidden_size is 4096"):
        GLM54Media({"hidden_size": 4096})


def test_pad_to_picks_the_smallest_call_that_holds_the_patches(expect_error):
    assert [_pad_to(n) for n in (1, 1024, 1025, 8193, 32768)] == [1056, 1056, 2080, 10272, 32800]  # call + a pad tile
    with expect_error(ValueError, "largest tower call"):
        _pad_to(32769)


def test_prepare_imports_no_ttnn():
    code = (
        "import sys; from PIL import Image; from models.demos.glm53_flash.multimodal.media import GLM54Media; "
        "GLM54Media({'hidden_size': 6144}).prepare_image(Image.new('RGB', (64, 64))); assert 'ttnn' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_stub_encode_writes_a_value_prefill_reads(expect_error):
    media = GLM54Media(HF_CONFIG)
    item = pickle.loads(pickle.dumps(media.prepare_image(_image(448, 672))))  # the service sends items to a worker
    media.load(None, None, "image", {"stub_embeddings": True})
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    with expect_error(ValueError, "C-contiguous"):
        media.encode([item], [buf[:-1]])
    assert not any(buf)
    media.encode([item], [buf])
    assert media_format.Header.read(buf) == media_format.Header(media_format.MediaKind.IMAGE, (16, 24))
    assert np.array_equal(media_format.embeddings(buf, 6144), _stub_rows(item, 6144))


def test_header_grid_round_trips(expect_error):
    buf = memoryview(bytearray(media_format.stored_nbytes(6, 64)))
    for grid in [None, (2, 3)]:
        media_format.Header(media_format.MediaKind.IMAGE, grid).write(buf)
        assert media_format.Header.read(buf).grid == grid
    assert bytes(buf[:16]) == bytes(8) + (2).to_bytes(4, "little") + (3).to_bytes(4, "little")
    with expect_error(ValueError, "two positive token counts"):
        media_format.Header(media_format.MediaKind.IMAGE, (2, 0))
    buf[8:12] = (0).to_bytes(4, "little")  # a grid of no rows
    with expect_error(ValueError, "two positive token counts"):
        media_format.Header.read(buf)


@pytest.mark.parametrize("stage", ["read", "build", "warm-up"])
def test_a_failed_load_frees_the_tower_and_the_weights(monkeypatch, expect_error, stage):
    """Whichever step fails, load releases the tower it built, and the error, while the caller keeps it, holds no
    host weights."""
    from models.demos.glm53_flash.tt import multimodal, vision

    class Weights(dict):
        pass

    refs, released = [], []

    def read(cfg, seed):
        weights = Weights(w=0)
        refs.append(weakref.ref(weights))
        if stage == "read":
            raise RuntimeError(stage)
        return weights

    def build(mesh_device, cfg, weights, **kw):
        if stage == "build":
            raise RuntimeError(stage)
        return "tower"

    monkeypatch.setattr(vision, "synthetic_vision_weights", read)
    monkeypatch.setattr(vision, "TtVisionTower", build)
    monkeypatch.setattr(multimodal, "_tower_call", Mock(side_effect=RuntimeError("warm-up")))
    monkeypatch.setattr(multimodal, "release_vision_tower", released.append)
    media = GLM54Media(HF_CONFIG)
    with expect_error(RuntimeError, stage) as error:  # held through the check, as a caller would
        media.load(object(), None, "image", {"synthetic_weights": True})
    assert refs[0]() is None, error.value
    assert released == (["tower"] if stage == "warm-up" else []) and media._tower is None


def test_load_builds_the_tower_from_the_checkpoint(monkeypatch, tmp_path, expect_error):
    """The checkpoint's config.json gives the tower's config, GLM-5.4's with no swiglu_limit (no clamp), and its
    model.visual.* weights the tower's. A weights_path that is no directory, a config without vision_config, a tower of
    another width (GLM-5.3-Flash's 4096), another image token and a checkpoint without the tower's weights are
    refused."""
    from models.demos.glm53_flash.tt import multimodal, vision

    v = dict(depth=24, hidden_size=1024, num_heads=16, intermediate_size=4096, out_hidden_size=6144)
    v |= dict(projection_intermediate_size=10240, patch_size=14, temporal_patch_size=2, in_channels=3)
    v |= dict(spatial_merge_size=2, rms_norm_eps=1e-5)
    ids = dict(image_token_id=IMAGE_TOKEN_ID, image_start_token_id=154830, image_end_token_id=154831)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": v, **ids}))
    built = []
    monkeypatch.setattr(vision, "load_vision_weights", lambda snapshot: {"from": snapshot})
    monkeypatch.setattr(
        vision, "TtVisionTower", lambda mesh_device, cfg, weights, **kw: built.append((cfg, weights)) or "tower"
    )
    monkeypatch.setattr(multimodal, "_tower_call", Mock())
    media = GLM54Media(HF_CONFIG)
    with expect_error(ValueError, "checkpoint directory"):
        media.load(object(), str(tmp_path / "missing"), "image", {})
    media.load(object(), str(tmp_path), "image", {})
    ((cfg, weights),) = built
    assert (cfg.out_hidden_size, cfg.swiglu_limit, weights) == (6144, None, {"from": str(tmp_path)})
    assert media._tower == "tower"

    for config, match in (
        (ids, "not a GLM-5.4 config"),
        ({"vision_config": v | {"out_hidden_size": 4096}, **ids}, "4096"),
        ({"vision_config": v, **ids, "image_token_id": IMAGE_TOKEN_ID + 1}, f"image token {IMAGE_TOKEN_ID + 1}"),
    ):
        (tmp_path / "config.json").write_text(json.dumps(config))
        with expect_error(ValueError, match):
            GLM54Media(HF_CONFIG).load(object(), str(tmp_path), "image", {})

    (tmp_path / "config.json").write_text(json.dumps({"vision_config": v, **ids}))
    monkeypatch.setattr(vision, "load_vision_weights", lambda snapshot: {})
    with expect_error(ValueError, "no model.visual"):
        GLM54Media(HF_CONFIG).load(object(), str(tmp_path), "image", {})


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("weights", ["synthetic", pytest.param("glm54", marks=pytest.mark.timeout(1800))])
def test_encode_matches_the_tower(mesh_device, weights, monkeypatch):
    """encode's stored rows are the 6144 tower's output on the item's pixel_values, bit for bit, and encode compiles
    no program that load did not."""
    from models.demos.glm53_flash.tt.multimodal import _tower_call, release_vision_tower
    from models.demos.glm53_flash.tt.vision import (
        GLM53VisionConfig,
        TtVisionTower,
        load_vision_weights,
        synthetic_vision_weights,
    )

    snapshot = os.environ.get(GLM54_ENV) if weights == "glm54" else None
    if weights == "glm54" and not snapshot:
        pytest.skip(f"GLM-5.4's checkpoint: set ${GLM54_ENV}")
    if not snapshot:  # as in unit CI: all call sizes take about 10 min to compile on a cold cache
        monkeypatch.setattr(
            "models.demos.glm53_flash.multimodal.media.CALL_PATCHES", (CALL_PATCHES[0], CALL_PATCHES[-1])
        )
    media = GLM54Media(HF_CONFIG)
    media.load(mesh_device, snapshot, "image", {"synthetic_weights": not snapshot})
    programs = mesh_device.num_program_cache_entries()
    item = media.prepare_image(_image(2520, 2800))  # scaled to the processor's budget
    assert _pad_to(item.n_patches) == _pad_to(CALL_PATCHES[-1])
    buf = memoryview(bytearray(media.stored_nbytes(item)))
    media.encode([item], [buf])
    encoded = mesh_device.num_program_cache_entries()
    media.close()
    assert encoded == programs, "encode compiled a program that load did not"

    if snapshot:
        cfg = GLM53VisionConfig.from_snapshot(snapshot)
        tower = TtVisionTower(mesh_device, cfg, load_vision_weights(snapshot), **TOWER_KW)
    else:
        cfg = GLM53VisionConfig(out_hidden_size=6144, swiglu_limit=None)
        tower = TtVisionTower(mesh_device, cfg, synthetic_vision_weights(cfg, seed=0), **TOWER_KW)
    (want,) = _tower_call(tower, *media.pixel_values(item), pad_to=_pad_to(item.n_patches))
    release_vision_tower(tower)
    want = want.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(media_format.embeddings(buf, 6144), want)
