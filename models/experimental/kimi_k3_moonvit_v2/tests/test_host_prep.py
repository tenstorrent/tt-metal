# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: `tests.host_prep` (the readable host-side prep for the device) against the reference modules, and
`tt.host_fill` (the same inputs built fast for the device inputs) against `tests.host_prep`, bit for bit."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.tt import host_fill, image_prep
from models.experimental.kimi_k3_moonvit_v2.reference.kimi_k3_vision import load_vision_config
from models.experimental.kimi_k3_moonvit_v2.reference.modeling_kimi_k3 import (
    MoonViT3dPretrainedModel,
    Rope2DPosEmbRepeated,
    VisionTowerConfig,
    apply_rope,
    tpool_patch_merger,
)
from models.experimental.kimi_k3_moonvit_v2.tests.common import random_patches, random_tensor
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    EACH_BUCKET,
    HOST_PREP_IMAGES,
    HOST_PREP_IMAGES_AND_VIDEOS,
    HOST_PREP_VIDEOS,
)
from models.experimental.kimi_k3_moonvit_v2.tt.bucket_config import select_bucket
from models.experimental.kimi_k3_moonvit_v2.tt.host_config import TILE_SIZE
from models.experimental.kimi_k3_moonvit_v2.tt.rope import rot_transformation_mat


@pytest.fixture(scope="module")
def tower():
    torch.manual_seed(0)
    vt_config = VisionTowerConfig(load_vision_config())
    return MoonViT3dPretrainedModel(vt_config).eval()


@torch.no_grad()
def test_patch_embed_is_a_matmul(config, tower):
    pixels, _ = random_patches(config, [(1, 4, 6)])
    weight = tower.patch_embed.proj.weight.reshape(config.hidden_size, config.patch_dim)
    torch.testing.assert_close(
        host_prep.patches_to_rows(pixels) @ weight.T, tower.patch_embed.proj(pixels).flatten(1), rtol=1e-4, atol=1e-4
    )


def test_time_embeds_match_reference(config, tower):
    """The reference builds `time_weight` at init (not in the checkpoint); time_embeds is it, bit for bit."""
    expected = tower.patch_embed.pos_emb.time_weight[:, 0]
    assert torch.equal(host_fill.time_embeds(config.hidden_size, config.pos_emb_time), expected)


@HOST_PREP_IMAGES_AND_VIDEOS
@torch.no_grad()
def test_grid_pos_embeds(config, tower, grid):
    """Position embeddings of a still image or a video chunk (with the time embedding), as the reference adds them."""
    ((t, h, w),) = grid
    zeros = torch.zeros(t * h * w, config.hidden_size)
    expected = tower.patch_embed.pos_emb(zeros, torch.tensor(grid))
    actual = host_prep.grid_pos_embeds(config, tower.patch_embed.pos_emb.weight, t, h, w)
    torch.testing.assert_close(actual, expected)


@HOST_PREP_VIDEOS
def test_rope_tables_match_complex_rope_for_video(config, grid):
    """The device tables of a chunk (one frame's repeated per frame, in window order) rotate as the reference does."""
    ((t, h, w),) = grid
    n = t * h * w
    q = random_tensor(n, config.num_attention_heads, config.head_dim, dtype=torch.float32)
    freqs_cis = Rope2DPosEmbRepeated(config.head_dim, config.max_side_patches, config.max_side_patches).get_freqs_cis(
        torch.tensor(grid), device=torch.device("cpu")
    )
    expected, _ = apply_rope(q, q, freqs_cis)

    k = config.merge_kernel_size
    padded_length = select_bucket(config, t, h, w).padded_length
    cos, sin = (table[:n] for table in host_prep.rope_tables(config, t, h, w, padded_length))
    q_window = host_prep.to_window_order(q, t, h, w, k).transpose(0, 1)
    actual = host_prep.from_window_order(host_prep.apply_rope(q_window, cos, sin).transpose(0, 1), t, h, w, k)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@HOST_PREP_IMAGES
def test_rope_cos_sin_matches_complex_rope(config, grid):
    ((_, h, w),) = grid
    q = random_tensor(h * w, config.num_attention_heads, config.head_dim, dtype=torch.float32)
    freqs_cis = Rope2DPosEmbRepeated(config.head_dim, config.max_side_patches, config.max_side_patches).get_freqs_cis(
        torch.tensor(grid), device=torch.device("cpu")
    )
    expected, _ = apply_rope(q, q, freqs_cis)

    cos, sin = host_prep.rope_cos_sin(config, h, w)
    actual = host_prep.apply_rope(q.transpose(0, 1), cos, sin).transpose(0, 1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_rotate_pairs_is_the_device_trans_mat(config):
    trans_mat = rot_transformation_mat()[0, 0]  # one 32x32 tile, applied per tile of head_dim
    x = random_tensor(5, config.head_dim, dtype=torch.float32)
    tiled = (x.unflatten(-1, (-1, TILE_SIZE)) @ trans_mat).flatten(-2)
    torch.testing.assert_close(host_prep.rotate_pairs(x), tiled)


@HOST_PREP_IMAGES
def test_window_order_merges_by_reshape(config, grid):
    """Window order makes the merger a reshape of consecutive rows into the reference's tokens."""
    ((_, h, w),) = grid
    x = random_tensor(h * w, config.hidden_size, dtype=torch.float32)
    (expected,) = tpool_patch_merger(x, torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    window = host_prep.to_window_order(x, 1, h, w, config.merge_kernel_size)
    torch.testing.assert_close(window.reshape(-1, config.merge_area, config.hidden_size), expected)
    torch.testing.assert_close(host_prep.from_window_order(window, 1, h, w, config.merge_kernel_size), x)


@HOST_PREP_VIDEOS
def test_window_order_merges_video_by_reshape(config, grid):
    """In window order a chunk's window is 4t consecutive rows, frame by frame, so the merger is a reshape to the t
    merged tokens of each window side by side and their mean: the reference's tokens, averaged over frames."""
    ((t, h, w),) = grid
    x = random_tensor(t * h * w, config.hidden_size, dtype=torch.float32)
    (expected,) = tpool_patch_merger(x, torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    window = host_prep.to_window_order(x, t, h, w, config.merge_kernel_size)
    merged = window.reshape(-1, t, config.merged_dim).mean(dim=1)
    torch.testing.assert_close(merged.reshape(-1, config.merge_area, config.hidden_size), expected)
    torch.testing.assert_close(host_prep.from_window_order(window, t, h, w, config.merge_kernel_size), x)


@EACH_BUCKET
def test_prepare_host_inputs(config, tower, bucket):
    h, w = 20, 44  # 880 patches: every bucket holds it
    pixels, grid_thws = random_patches(config, [(1, h, w)])
    n, rows = h * w, bucket.padded_length
    inputs = host_prep.prepare_host_inputs(config, tower.patch_embed.pos_emb.weight, pixels, grid_thws, rows)
    assert inputs["logical_n"] == n
    assert inputs["patches"].shape == (rows, config.padded_patch_dim)
    assert not inputs["patches"][:, config.patch_dim :].any()
    assert inputs["pos_emb"].shape == (rows, config.hidden_size)
    assert inputs["cos"].shape == inputs["sin"].shape == (rows, config.head_dim)
    for key in ("patches", "pos_emb", "cos", "sin"):
        assert not inputs[key][n:].any(), key

    # Every per-row input shares the window order.
    cos, sin = host_prep.rope_cos_sin(config, h, w)
    torch.testing.assert_close((inputs["cos"], inputs["sin"]), host_prep.rope_tables(config, 1, h, w, rows))
    raster = {
        "patches": host_prep.patch_rows(config, pixels),
        "pos_emb": host_fill.pos_embeds(tower.patch_embed.pos_emb.weight, h, w, config.pos_emb_interpolation_mode),
        "cos": cos,
        "sin": sin,
    }
    for key, value in raster.items():
        torch.testing.assert_close(inputs[key][:n], host_prep.to_window_order(value, 1, h, w, config.merge_kernel_size))


@pytest.mark.parametrize("extra", [-1, 1], ids=["fewer", "more"])
def test_prepare_host_inputs_rejects_wrong_row_count(config, tower, expect_error, extra):
    h, w = 4, 6
    pixels, _ = random_patches(config, [(1, h * w + extra, 1)])
    padded_length = select_bucket(config, 1, h, w).padded_length
    with expect_error(ValueError, "pixel_values"):
        host_prep.prepare_host_inputs(
            config, tower.patch_embed.pos_emb.weight, pixels, torch.tensor([[1, h, w]]), padded_length
        )


@pytest.fixture(scope="module")
def fill_weight(config):
    return torch.randn(64, 64, config.hidden_size, generator=torch.Generator().manual_seed(0))


@HOST_PREP_IMAGES
def test_host_fill_matches_prepare_host_inputs(config, fill_weight, grid):
    """Every input host_fill builds is prepare_host_inputs' (before its padding), bit for bit, and the patches are
    also bit for bit after the cast to the device's bf16."""
    ((_, h, w),) = grid
    p = config.patch_size
    pixels = np.random.default_rng(h * 1000 + w).integers(0, 256, (h * p, w * p, 3), dtype=np.uint8)
    pixel_values, grid_thws = image_prep.pixels_to_patches(pixels, config)
    padded_length = select_bucket(config, 1, h, w).padded_length
    expected = host_prep.prepare_host_inputs(config, fill_weight, pixel_values, grid_thws, padded_length)
    n = h * w
    for dtype in (torch.bfloat16, torch.float32):
        want = expected["patches"][:n].to(dtype)
        from_pixels = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
        host_fill.normalized_patches_into(from_pixels, pixels, config)
        assert torch.equal(from_pixels, want), f"normalized_patches_into, {dtype}"
        from_values = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
        host_fill.patch_values_into(from_values, pixel_values, 1, h, w, config)
        assert torch.equal(from_values, want), f"patch_values_into, {dtype}"
    pos = host_fill.pos_embed_window_rows(config, fill_weight, 1, h, w)
    assert torch.equal(pos, expected["pos_emb"][:n])
    # The checkpoint loads bf16: it must take the batched path too, with the same values.
    bf16 = fill_weight.to(torch.bfloat16)
    want = host_prep.to_window_order(
        host_fill.pos_embeds(bf16, h, w, config.pos_emb_interpolation_mode), 1, h, w, config.merge_kernel_size
    )
    assert host_fill.channel_chunks(bf16) is not None
    assert torch.equal(host_fill.pos_embed_window_rows(config, bf16, 1, h, w), want.float())
    cos, sin = host_fill.rope_window_rows(config, 1, h, w)
    assert torch.equal(cos, expected["cos"][:n]) and torch.equal(sin, expected["sin"][:n])


@HOST_PREP_VIDEOS
def test_host_fill_matches_prepare_host_inputs_for_video(config, fill_weight, grid):
    """For a video chunk, every input host_fill builds is prepare_host_inputs' (before its padding), bit for bit, with
    the float32 checkpoint weight and the bf16 one the model loads."""
    ((t, h, w),) = grid
    pixel_values, grid_thws = random_patches(config, grid, seed=t * 1000 + h)
    n = t * h * w
    padded_length = select_bucket(config, t, h, w).padded_length
    for weight in (fill_weight, fill_weight.to(torch.bfloat16)):
        expected = host_prep.prepare_host_inputs(config, weight, pixel_values, grid_thws, padded_length)
        assert expected["logical_n"] == n and expected["frames"] == t
        for dtype in (torch.bfloat16, torch.float32):
            from_values = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
            host_fill.patch_values_into(from_values, pixel_values, t, h, w, config)
            assert torch.equal(from_values, expected["patches"][:n].to(dtype)), f"patch_values_into, {dtype}"
        pos = host_fill.pos_embed_window_rows(config, weight, t, h, w)
        assert torch.equal(pos, expected["pos_emb"][:n].float()), weight.dtype
    cos, sin = host_fill.rope_window_rows(config, t, h, w)
    assert torch.equal(cos, expected["cos"][:n]) and torch.equal(sin, expected["sin"][:n])


@HOST_PREP_VIDEOS
def test_normalized_patches_into_for_video(config, grid):
    """A chunk's uint8 frames [t, H, W, 3] normalized straight into the rows: prepare_host_inputs' patches of the same
    frames, bit for bit, in bf16 and float32."""
    ((t, h, w),) = grid
    p = config.patch_size
    frames = np.random.default_rng(t * 1000 + h).integers(0, 256, (t, h * p, w * p, 3), dtype=np.uint8)
    pixel_values, grid_thws = image_prep.pixels_to_patches(frames, config)
    weight = torch.zeros(64, 64, config.hidden_size)
    padded_length = select_bucket(config, t, h, w).padded_length
    expected = host_prep.prepare_host_inputs(config, weight, pixel_values, grid_thws, padded_length)["patches"]
    n = t * h * w
    for dtype in (torch.bfloat16, torch.float32):
        rows = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
        host_fill.normalized_patches_into(rows, frames, config)
        assert torch.equal(rows, expected[:n].to(dtype)), dtype


def test_pos_embed_window_rows_falls_back_for_other_weights(config):
    """A weight the batched interpolation cannot take (non-contiguous here) goes through pos_embeds itself."""
    weight = torch.randn(config.hidden_size, 64, 64).permute(1, 2, 0)
    assert host_fill.channel_chunks(weight) is None
    expected = host_prep.to_window_order(
        host_fill.pos_embeds(weight, 6, 20, config.pos_emb_interpolation_mode), 1, 6, 20, config.merge_kernel_size
    )
    assert torch.equal(host_fill.pos_embed_window_rows(config, weight, 1, 6, 20), expected)
