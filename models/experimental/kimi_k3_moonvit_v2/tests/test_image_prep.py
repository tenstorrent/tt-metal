# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: `tt.image_prep` (image -> patches, layer-1 padding) against the HF processor copied into
`reference/`, and its hand-off to `host_prep.prepare_host_inputs` (layer-2 padding)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from models.experimental.kimi_k3_moonvit_v2.reference.kimi_k3_vision_processing import KimiK3VisionProcessor
from models.experimental.kimi_k3_moonvit_v2.reference.media_utils import navit_resize_image
from models.experimental.kimi_k3_moonvit_v2.tt import host_prep, image_prep
from models.experimental.kimi_k3_moonvit_v2.tt.video_prep import frame_config
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import (
    IN_PATCH_LIMIT,
    IN_PATCH_LIMIT_EACH_FRAME,
    IN_PATCH_LIMIT_VIDEO,
    MAX_NUM_FRAMES_EACH_VIDEO,
    SAMPLE_FPS,
    TIMESTAMP_MODE,
    MAX_CHUNK_PATCHES,
    MAX_FRAME_PATCHES,
    MAX_PROCESSOR_PATCHES,
    RING_ROW_MULTIPLE,
    TEMPORAL_MERGE_KERNEL_SIZE,
)

PREPROCESSOR_CONFIG = Path(__file__).parents[1] / "reference" / "preprocessor_config.json"


@pytest.fixture(scope="module")
def media_proc_cfg() -> dict:
    return json.loads(PREPROCESSOR_CONFIG.read_text())["media_proc_cfg"]


@pytest.fixture(scope="module")
def processor(media_proc_cfg) -> KimiK3VisionProcessor:
    return KimiK3VisionProcessor(media_proc_cfg=media_proc_cfg)


def hf_preprocess(processor: KimiK3VisionProcessor, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    # A new dict per call: HF overwrites media["image"] in place.
    out = processor.preprocess([{"type": "image", "image": image}])
    return out["pixel_values"], out["grid_thws"]


def random_image(width: int, height: int, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.frombytes("RGB", (width, height), rng.bytes(3 * width * height))


def mode_image(mode: str, width: int, height: int, transparency: bool = False, seed: int = 0) -> Image.Image:
    """A random image of `mode`, optionally with the transparency information Pillow reads from a PNG tRNS chunk."""
    rng = np.random.default_rng(seed)
    if mode == "1":
        image = Image.fromarray(rng.integers(0, 2, (height, width), dtype=np.uint8) * 255).convert("1")
    elif mode == "I;16":
        image = Image.frombytes(mode, (width, height), rng.bytes(2 * width * height))
    else:
        bands = len(Image.new(mode, (1, 1)).getbands())
        image = Image.frombytes(mode, (width, height), rng.bytes(bands * width * height))
    if mode in ("P", "PA"):
        image.putpalette(rng.bytes(768))
    if transparency:
        # A palette alpha table, or a color key (one gray level for L, a three-channel tuple for RGB).
        image.info["transparency"] = rng.bytes(256) if mode == "P" else image.getpixel((0, 0))
    return image


def hf_plan(width: int, height: int, cfg: dict) -> image_prep.ResizePlan:
    r = navit_resize_image(
        width,
        height,
        cfg["patch_size"],
        cfg["merge_kernel_size"],
        cfg["in_patch_limit"],
        cfg["patch_limit_on_one_side"],
        cfg["fixed_output_tokens"],
    )
    p, m = cfg["patch_size"], cfg["merge_kernel_size"]
    return image_prep.ResizePlan(
        r["new_width"],
        r["new_height"],
        r["pad_width"],
        r["pad_height"],
        (r["new_height"] + r["pad_height"]) // p,
        (r["new_width"] + r["pad_width"]) // p,
    )


# (width, height) -> padded grid (h, w)
KNOWN_GRIDS = {
    (1889, 7377): (510, 132),  # the largest HF grid, 67,320 patches
    (3590, 3590): (258, 258),  # over `in_patch_limit` from padding alone
    (6000, 4000): (210, 316),  # area-limited, over `in_patch_limit`
    (4662, 4662): (256, 256),  # area-limited, within `in_patch_limit`
    (4032, 3024): (216, 288),
    (3840, 2160): (156, 276),
    (1920, 1080): (78, 138),
    (8000, 300): (20, 512),
    (35, 35): (4, 4),
}
EDGE_SIDES = (1, 27, 28, 29, 7168, 7169)
# (width, height) -> padded grid (h, w) of one video frame, resized to `in_patch_limit_each_frame`
KNOWN_FRAME_GRIDS = {
    (489, 7081): (496, 36),  # the largest frame grid, 17,856 patches
    (3840, 2160): (98, 172),
    (1920, 1080): (78, 138),
}


def frame_cfg(media_proc_cfg: dict) -> dict:
    return {**media_proc_cfg, "in_patch_limit": media_proc_cfg["in_patch_limit_each_frame"]}


@pytest.mark.parametrize("limit", ["image", "frame"])
def test_resize_plan_matches_hf(config, media_proc_cfg, limit):
    if limit == "frame":
        config, media_proc_cfg, known = frame_config(config), frame_cfg(media_proc_cfg), KNOWN_FRAME_GRIDS
    else:
        known = KNOWN_GRIDS
    rng = np.random.default_rng(0)
    sizes = [tuple(map(int, s)) for s in rng.integers(1, 20001, size=(20000, 2))]
    sizes += list(known) + [(a, b) for a in EDGE_SIDES for b in EDGE_SIDES]
    for width, height in sizes:
        assert image_prep.resize_plan(width, height, config) == hf_plan(width, height, media_proc_cfg), (width, height)
    for (width, height), grid in known.items():
        plan = image_prep.resize_plan(width, height, config)
        assert (plan.grid_h, plan.grid_w) == grid, (width, height)


def test_max_patches_holds_the_largest_grid(config):
    """The default `max_patches` holds the largest grid HF makes for any image size and the largest video
    chunk (`temporal_merge_kernel_size` frames of the largest frame grid), with the least padding
    `resolve_parallel` and ring attention allow (`RING_ROW_MULTIPLE`)."""
    plan = image_prep.resize_plan(1889, 7377, config)
    assert plan.grid_h * plan.grid_w == MAX_PROCESSOR_PATCHES
    assert all(h * w <= MAX_PROCESSOR_PATCHES for h, w in KNOWN_GRIDS.values())
    frame = image_prep.resize_plan(489, 7081, frame_config(config))
    assert frame.grid_h * frame.grid_w == MAX_FRAME_PATCHES
    assert all(h * w <= MAX_FRAME_PATCHES for h, w in KNOWN_FRAME_GRIDS.values())
    assert MAX_CHUNK_PATCHES > MAX_PROCESSOR_PATCHES
    assert config.max_patches % RING_ROW_MULTIPLE == 0
    assert 0 <= config.max_patches - MAX_CHUNK_PATCHES < RING_ROW_MULTIPLE


@pytest.mark.parametrize("size, grid", [((6000, 4000), "210x316"), ((3590, 3590), "258x258")], ids=["area", "padding"])
def test_rejects_over_limit(config, expect_error, monkeypatch, size, grid):
    """With a `max_patches` under the processor's largest grid, an image over it is rejected before the resize."""
    config = dataclasses.replace(config, max_patches=IN_PATCH_LIMIT)
    image = Image.new("RGB", size)

    def no_resize(*args, **kwargs):
        raise AssertionError("the grid check must come before the resize")

    monkeypatch.setattr(Image.Image, "resize", no_resize)
    with expect_error(ValueError, f"image {size[0]}x{size[1]}: grid {grid} exceeds .* {config.max_patches} patches"):
        image_prep.image_to_patches(image, config)


UNDER_LIMIT = ((4032, 3024), (3584, 3584), (4662, 4662), (8000, 300), (6000, 4000), (3590, 3590), (1889, 7377))


@pytest.mark.parametrize("size", UNDER_LIMIT, ids=[f"{w}x{h}" for w, h in UNDER_LIMIT])
def test_accepts_under_limit(config, size):
    pixel_values, grid_thws = image_prep.image_to_patches(Image.new("RGB", size), config)
    _, h, w = grid_thws[0].tolist()
    assert h * w <= config.max_patches
    assert pixel_values.shape == (h * w, 3, config.patch_size, config.patch_size)


NON_RGB = (
    ("RGBA", False),
    ("LA", False),
    ("PA", False),
    ("P", True),
    ("L", True),
    ("RGB", True),
    ("L", False),
    ("P", False),
    ("1", False),
    ("CMYK", False),
    ("I;16", False),
)
NON_RGB_IDS = [f"{mode}{'+tRNS' if transparency else ''}" for mode, transparency in NON_RGB]
NON_RGB_SIZES = ((35, 35), (100, 57), (8000, 300), (300, 8000))
NON_RGB_SIZE_IDS = ["35x35", "100x57", "8000x300_resized", "300x8000_resized"]


@pytest.mark.parametrize("size", NON_RGB_SIZES, ids=NON_RGB_SIZE_IDS)
@pytest.mark.parametrize("mode, transparency", NON_RGB, ids=NON_RGB_IDS)
def test_non_rgb_matches_hf(config, processor, mode, transparency, size):
    image = mode_image(mode, *size, transparency=transparency)
    pixel_values, grid_thws = image_prep.image_to_patches(image.copy(), config)
    hf_pixel_values, hf_grid_thws = hf_preprocess(processor, image)
    assert torch.equal(grid_thws, hf_grid_thws)
    assert pixel_values.dtype == hf_pixel_values.dtype and torch.equal(pixel_values, hf_pixel_values)


def test_chessboard():
    board = image_prep.chessboard(20, 28)
    assert board.dtype == np.uint8 and board.shape == (20, 28, 1)
    white, gray = image_prep.CHESSBOARD_WHITE, image_prep.CHESSBOARD_GRAY
    assert (board[:8, :8] == white).all() and (board[:8, 8:16] == gray).all() and (board[:8, 16:24] == white).all()
    assert (board[8:16, :8] == gray).all() and (board[8:16, 8:16] == white).all()
    assert (board[16:, :8] == white).all() and (board[:8, 24:] == gray).all()


def test_transparent_pixels_show_the_chessboard(config):
    """Opaque pixels keep their colour, clear ones show the board, and half-clear ones are the truncated mean."""
    rgba = np.zeros((16, 16, 4), np.uint8)
    rgba[:, :, :3] = (10, 100, 201)
    rgba[:8, :, 3] = 255
    rgba[8:, 8:, 3] = 128
    out = image_prep.resize_image(Image.fromarray(rgba), config)
    assert out.shape == (28, 28, 3)
    assert (out[:8, :16] == (10, 100, 201)).all()
    assert (out[8:16, :8] == image_prep.CHESSBOARD_GRAY).all()
    half = np.float32(128) / np.float32(255)
    expected = (half * np.float32([10, 100, 201]) + (1 - half) * np.float32(image_prep.CHESSBOARD_WHITE)).astype(
        np.uint8
    )
    assert (out[8:16, 8:16] == expected).all()
    assert not out[16:].any() and not out[:, 16:].any()


@pytest.mark.parametrize(
    "pixels,message",
    [
        (np.zeros((28, 28, 3), np.float32), "uint8"),
        (np.zeros((28, 28), np.uint8), "uint8"),
        (np.zeros((28, 28, 4), np.uint8), "uint8"),
        (np.zeros((28, 42, 3), np.uint8), "W of 28"),  # whole patches, not whole merge windows
        (np.zeros((14, 28, 3), np.uint8), "H a multiple of 28"),
        (np.zeros((2, 28, 42, 3), np.uint8), "W of 28"),
        (np.zeros((2, 1, 28, 28, 3), np.uint8), "uint8"),
        (np.zeros((5, 28, 28, 3), np.uint8), "t=5 frames"),
    ],
)
def test_pixels_to_patches_rejects(config, expect_error, pixels, message):
    with expect_error(ValueError, message):
        image_prep.pixels_to_patches(pixels, config)


@pytest.mark.parametrize("t", [1, 2, 3, 4])
def test_pixels_to_patches_of_a_chunk_is_its_frames(config, t):
    """A video chunk [t, H, W, 3] gives each frame's patches, frame after frame, and grid [[t, h, w]]."""
    frames = np.random.default_rng(t).integers(0, 256, (t, 56, 84, 3), dtype=np.uint8)
    pixel_values, grid_thws = image_prep.pixels_to_patches(frames, config)
    assert torch.equal(grid_thws, torch.tensor([[t, 4, 6]]))
    each = [image_prep.pixels_to_patches(frame, config)[0] for frame in frames]
    assert torch.equal(pixel_values, torch.cat(each))
    assert image_prep.check_pixels(frames, config) == (t, 4, 6)
    assert image_prep.check_pixels(frames[0], config) == (1, 4, 6)


SIZES = ((1, 1), (35, 35), (100, 57), (1920, 1080), (8000, 300), (300, 8000), (4662, 4662))


@pytest.mark.parametrize("size", SIZES, ids=[f"{w}x{h}" for w, h in SIZES])
def test_image_to_patches_matches_hf(config, processor, size):
    image = random_image(*size)
    pixel_values, grid_thws = image_prep.image_to_patches(image, config)
    hf_pixel_values, hf_grid_thws = hf_preprocess(processor, image)
    assert grid_thws.dtype == hf_grid_thws.dtype and torch.equal(grid_thws, hf_grid_thws)
    assert pixel_values.dtype == hf_pixel_values.dtype and torch.equal(pixel_values, hf_pixel_values)


@pytest.mark.parametrize("size", SIZES, ids=[f"{w}x{h}" for w, h in SIZES])
def test_resize_array_matches_resize_image(config, size):
    image = random_image(*size)
    expected = image_prep.resize_image(image, config)
    actual = image_prep.resize_array(np.asarray(image), config)
    assert actual.dtype == np.uint8 and np.array_equal(actual, expected)


def test_resize_array_skips_pil_at_scale_one(config, monkeypatch):
    """An image the plan does not shrink is only padded: at scale 1 Pillow's resize returns a copy."""

    def no_resize(*args, **kwargs):
        raise AssertionError("an image that needs no resize must not go through PIL")

    pixels = np.asarray(random_image(100, 57))
    monkeypatch.setattr(Image.Image, "resize", no_resize)
    monkeypatch.setattr(Image, "fromarray", no_resize)
    padded = image_prep.resize_array(pixels, config)
    assert padded.shape == (84, 112, 3)
    assert np.array_equal(padded[:57, :100], pixels) and not padded[57:].any() and not padded[:, 100:].any()


@pytest.mark.parametrize(
    "media",
    [
        np.zeros((28, 28, 3), np.float32),
        np.zeros((28, 28), np.uint8),
        np.zeros((28, 28, 4), np.uint8),
        np.zeros((0, 28, 3), np.uint8),
    ],
    ids=["float32", "2d", "rgba", "empty"],
)
def test_resize_array_rejects(config, expect_error, media):
    with expect_error(ValueError, "expected a non-empty uint8 RGB"):
        image_prep.resize_array(media, config)


def test_padding_is_black(config):
    """35x35 is padded to 56x56: patches 0 and 1 of each side are real, 2 is half pad, 3 is all pad."""
    image = random_image(35, 35)
    pixel_values, grid_thws = image_prep.image_to_patches(image, config)

    padded = np.pad(np.asarray(image), ((0, 21), (0, 21), (0, 0)), constant_values=0)
    x = (torch.from_numpy(padded).float() / 255 - 0.5) / 0.5
    expected = torch.stack(
        [x[14 * i : 14 * i + 14, 14 * j : 14 * j + 14].permute(2, 0, 1) for i in range(4) for j in range(4)]
    )
    assert torch.equal(grid_thws, torch.tensor([[1, 4, 4]]))
    assert torch.equal(pixel_values, expected)

    grid = pixel_values.reshape(4, 4, 3, 14, 14)
    assert (grid[3] == -1.0).all() and (grid[:, 3] == -1.0).all()
    assert (grid[2, :3, :, 7:] == -1.0).all() and (grid[:3, 2, ..., 7:] == -1.0).all()
    assert (grid[:2, :2] > -1.0).any()


def test_preprocessor_defaults(config, media_proc_cfg):
    assert config.in_patch_limit == media_proc_cfg["in_patch_limit"]
    assert IN_PATCH_LIMIT_EACH_FRAME == media_proc_cfg["in_patch_limit_each_frame"]
    assert TEMPORAL_MERGE_KERNEL_SIZE == media_proc_cfg["temporal_merge_kernel_size"]
    assert IN_PATCH_LIMIT_VIDEO == media_proc_cfg["in_patch_limit_video"]
    assert SAMPLE_FPS == media_proc_cfg["sample_fps"]
    assert MAX_NUM_FRAMES_EACH_VIDEO == media_proc_cfg["max_num_frames_each_video"]
    assert TIMESTAMP_MODE == media_proc_cfg["timestamp_mode"]
    assert config.patch_size == media_proc_cfg["patch_size"]
    assert config.max_side_patches == media_proc_cfg["patch_limit_on_one_side"]
    m = media_proc_cfg["merge_kernel_size"]
    assert config.merge_kernel_size == (m, m)
    assert media_proc_cfg["image_mean"] == [image_prep.IMAGE_MEAN] * 3
    assert media_proc_cfg["image_std"] == [image_prep.IMAGE_STD] * 3
    assert media_proc_cfg["transparent_bg_fill_stage"] == "after_resize"
    assert media_proc_cfg["transparent_bg_config"] == {
        "pattern": "chessboard",
        "chessboard_square_size": image_prep.CHESSBOARD_SQUARE,
        "chessboard_square_on_top_left": True,
        "chessboard_white_value": image_prep.CHESSBOARD_WHITE,
        "chessboard_gray_value": image_prep.CHESSBOARD_GRAY,
    }


def test_prepare_host_inputs_from_image(config):
    pixel_values, grid_thws = image_prep.image_to_patches(random_image(35, 35), config)
    pos_emb_weight = torch.randn(64, 64, config.hidden_size)  # the checkpoint's 64x64 position table
    inputs = host_prep.prepare_host_inputs(config, pos_emb_weight, pixel_values, grid_thws)
    n = inputs["logical_n"]
    assert n == 16

    raster = host_prep.from_window_order(inputs["patches"][:n], 4, 4, config.merge_kernel_size)
    assert torch.equal(raster, host_prep.patch_rows(config, pixel_values))
    all_pad = [4 * i + j for i in range(4) for j in range(4) if i == 3 or j == 3]
    assert len(all_pad) == 7
    assert (raster[all_pad, : config.patch_dim] == -1.0).all()
    assert not raster[:, config.patch_dim :].any()
    assert not inputs["patches"][n:].any()
