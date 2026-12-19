# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: `tt.host_prep` (the host-side prep for the device) against the reference modules, and `tt.host_fill` (the same
inputs built fast for the device inputs) against `tt.host_prep`, bit for bit."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.experimental.kimi_k3_moonvit_v2.tt import host_fill, host_prep, image_prep
from models.experimental.kimi_k3_moonvit_v2.reference.kimi_k3_vision import load_vision_config
from models.experimental.kimi_k3_moonvit_v2.reference.modeling_kimi_k3 import (
    MoonViT3dPretrainedModel,
    Rope2DPosEmbRepeated,
    VisionTowerConfig,
    apply_rope,
    tpool_patch_merger,
)
from models.experimental.kimi_k3_moonvit_v2.tests.common import GRIDS, VIDEO_GRIDS, random_patches, random_tensor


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


@pytest.mark.parametrize("grid", GRIDS.values(), ids=GRIDS.keys())
@torch.no_grad()
def test_pos_embeds(config, tower, grid):
    (_, h, w) = grid[0]
    zeros = torch.zeros(h * w, config.hidden_size)
    expected = tower.patch_embed.pos_emb(zeros, torch.tensor(grid))
    actual = host_prep.pos_embeds(tower.patch_embed.pos_emb.weight, h, w, config.pos_emb_interpolation_mode)
    torch.testing.assert_close(actual, expected)


def test_time_embeds_match_reference(config, tower):
    """The reference builds `time_weight` at init (not in the checkpoint); time_embeds is it, bit for bit."""
    expected = tower.patch_embed.pos_emb.time_weight[:, 0]
    assert torch.equal(host_prep.time_embeds(config.hidden_size, config.pos_emb_time), expected)


@pytest.mark.parametrize("grid", {**GRIDS, **VIDEO_GRIDS}.values(), ids={**GRIDS, **VIDEO_GRIDS}.keys())
@torch.no_grad()
def test_grid_pos_embeds(config, tower, grid):
    """Position embeddings of a still image or a video chunk (with the time embedding), as the reference adds them."""
    (t, h, w) = grid[0]
    zeros = torch.zeros(t * h * w, config.hidden_size)
    expected = tower.patch_embed.pos_emb(zeros, torch.tensor(grid))
    actual = host_prep.grid_pos_embeds(config, tower.patch_embed.pos_emb.weight, t, h, w)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("grid", VIDEO_GRIDS.values(), ids=VIDEO_GRIDS.keys())
def test_rope_tables_match_complex_rope_for_video(config, grid):
    """The device tables of a chunk (one frame's repeated per frame, in window order) rotate as the reference does."""
    (t, h, w) = grid[0]
    n = t * h * w
    q = random_tensor(n, config.num_attention_heads, config.head_dim, dtype=torch.float32)
    freqs_cis = Rope2DPosEmbRepeated(config.head_dim, config.max_side_patches, config.max_side_patches).get_freqs_cis(
        torch.tensor(grid), device=torch.device("cpu")
    )
    expected, _ = apply_rope(q, q, freqs_cis)

    k = config.merge_kernel_size
    cos, sin = (table[:n] for table in host_prep.rope_tables(config, h, w, t))
    q_window = host_prep.to_window_order(q, h, w, k, t).transpose(0, 1)
    actual = host_prep.from_window_order(host_prep.apply_rope(q_window, cos, sin).transpose(0, 1), h, w, k, t)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("grid", GRIDS.values(), ids=GRIDS.keys())
def test_rope_cos_sin_matches_complex_rope(config, grid):
    (_, h, w) = grid[0]
    q = random_tensor(h * w, config.num_attention_heads, config.head_dim, dtype=torch.float32)
    freqs_cis = Rope2DPosEmbRepeated(config.head_dim, config.max_side_patches, config.max_side_patches).get_freqs_cis(
        torch.tensor(grid), device=torch.device("cpu")
    )
    expected, _ = apply_rope(q, q, freqs_cis)

    cos, sin = host_prep.rope_cos_sin(config, h, w)
    actual = host_prep.apply_rope(q.transpose(0, 1), cos, sin).transpose(0, 1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_rotate_pairs_is_the_device_trans_mat(config):
    trans_mat = host_prep.rot_transformation_mat()[0, 0]  # one 32x32 tile, applied per tile of head_dim
    x = random_tensor(5, config.head_dim, dtype=torch.float32)
    tiled = (x.unflatten(-1, (-1, 32)) @ trans_mat).flatten(-2)
    torch.testing.assert_close(host_prep.rotate_pairs(x), tiled)


@pytest.mark.parametrize("grid", GRIDS.values(), ids=GRIDS.keys())
def test_window_order_merges_by_reshape(config, grid):
    """Window order makes the merger a reshape of consecutive rows into the reference's tokens."""
    (_, h, w) = grid[0]
    x = random_tensor(h * w, config.hidden_size, dtype=torch.float32)
    (expected,) = tpool_patch_merger(x, torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    window = host_prep.to_window_order(x, h, w, config.merge_kernel_size)
    torch.testing.assert_close(window.reshape(-1, config.merge_area, config.hidden_size), expected)
    torch.testing.assert_close(host_prep.from_window_order(window, h, w, config.merge_kernel_size), x)


@pytest.mark.parametrize("grid", VIDEO_GRIDS.values(), ids=VIDEO_GRIDS.keys())
def test_window_order_merges_video_by_reshape(config, grid):
    """In window order a chunk's window is 4t consecutive rows, frame by frame, so the merger is a reshape to the t
    merged tokens of each window side by side and their mean: the reference's tokens, averaged over frames."""
    (t, h, w) = grid[0]
    x = random_tensor(t * h * w, config.hidden_size, dtype=torch.float32)
    (expected,) = tpool_patch_merger(x, torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    window = host_prep.to_window_order(x, h, w, config.merge_kernel_size, t)
    merged = window.reshape(-1, t, config.merged_dim).mean(dim=1)
    torch.testing.assert_close(merged.reshape(-1, config.merge_area, config.hidden_size), expected)
    torch.testing.assert_close(host_prep.from_window_order(window, h, w, config.merge_kernel_size, t), x)


def test_prepare_host_inputs(config, tower):
    h, w = 40, 100
    pixels, grid_thws = random_patches(config, [(1, h, w)])
    inputs = host_prep.prepare_host_inputs(config, tower.patch_embed.pos_emb.weight, pixels, grid_thws)
    n, rows = h * w, config.max_patches
    assert inputs["logical_n"] == n
    assert inputs["patches"].shape == (rows, config.padded_patch_dim)
    assert not inputs["patches"][:, config.patch_dim :].any()
    assert inputs["pos_emb"].shape == (rows, config.hidden_size)
    assert inputs["cos"].shape == inputs["sin"].shape == (rows, config.head_dim)
    for key in ("patches", "pos_emb", "cos", "sin"):
        assert not inputs[key][n:].any(), key

    # Every per-row input shares the window order.
    cos, sin = host_prep.rope_cos_sin(config, h, w)
    torch.testing.assert_close((inputs["cos"], inputs["sin"]), host_prep.rope_tables(config, h, w))
    raster = {
        "patches": host_prep.patch_rows(config, pixels),
        "pos_emb": host_prep.pos_embeds(tower.patch_embed.pos_emb.weight, h, w, config.pos_emb_interpolation_mode),
        "cos": cos,
        "sin": sin,
    }
    for key, value in raster.items():
        torch.testing.assert_close(inputs[key][:n], host_prep.to_window_order(value, h, w, config.merge_kernel_size))


@pytest.mark.parametrize("extra", [-1, 1], ids=["fewer", "more"])
def test_prepare_host_inputs_rejects_wrong_row_count(config, tower, expect_error, extra):
    h, w = 4, 6
    pixels, _ = random_patches(config, [(1, h * w + extra, 1)])
    with expect_error(ValueError, "pixel_values"):
        host_prep.prepare_host_inputs(config, tower.patch_embed.pos_emb.weight, pixels, torch.tensor([[1, h, w]]))


# Grids for host_fill: window order needs h and w to be multiples of 2, interpolation is skipped only at 64x64, and the
# extremes of the side limit stress the RoPE tables.
FILL_GRIDS = [(2, 2), (6, 20), (20, 6), (64, 64), (100, 6), (2, 512), (512, 2), (148, 148)]


@pytest.fixture(scope="module")
def fill_weight(config):
    return torch.randn(64, 64, config.hidden_size, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("h,w", FILL_GRIDS, ids=[f"{h}x{w}" for h, w in FILL_GRIDS])
def test_host_fill_matches_prepare_host_inputs(config, fill_weight, h, w):
    """Every input host_fill builds is prepare_host_inputs' (before its padding), bit for bit, and the patches are
    also bit for bit after the cast to the device's bf16."""
    pixels = np.random.default_rng(h * 1000 + w).integers(0, 256, (h * 14, w * 14, 3), dtype=np.uint8)
    pixel_values, grid_thws = image_prep.pixels_to_patches(pixels, config)
    expected = host_prep.prepare_host_inputs(config, fill_weight, pixel_values, grid_thws)
    n = h * w
    for dtype in (torch.bfloat16, torch.float32):
        want = expected["patches"][:n].to(dtype)
        from_pixels = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
        host_fill.normalized_patches_into(from_pixels, pixels, config)
        assert torch.equal(from_pixels, want), f"normalized_patches_into, {dtype}"
        from_values = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
        host_fill.patch_values_into(from_values, pixel_values, h, w, config)
        assert torch.equal(from_values, want), f"patch_values_into, {dtype}"
    pos = host_fill.PosEmbedTable(fill_weight, config).window_rows(h, w)
    assert torch.equal(pos, expected["pos_emb"][:n])
    # The checkpoint loads bf16: it must take the batched path too, with the same values.
    bf16 = fill_weight.to(torch.bfloat16)
    table = host_fill.PosEmbedTable(bf16, config)
    want = host_prep.to_window_order(
        host_prep.pos_embeds(bf16, h, w, config.pos_emb_interpolation_mode), h, w, config.merge_kernel_size
    )
    assert table.batch is not None and torch.equal(table.window_rows(h, w), want.float())
    cos, sin = host_fill.rope_window_rows(config, h, w)
    assert torch.equal(cos, expected["cos"][:n]) and torch.equal(sin, expected["sin"][:n])


# (t, h, w) chunks for host_fill: every t of a chunk, the native table size, and the side limit.
FILL_VIDEO_GRIDS = [(2, 6, 20), (3, 20, 6), (4, 64, 64), (4, 2, 512)]


@pytest.mark.parametrize("t,h,w", FILL_VIDEO_GRIDS, ids=[f"{t}x{h}x{w}" for t, h, w in FILL_VIDEO_GRIDS])
def test_host_fill_matches_prepare_host_inputs_for_video(config, fill_weight, t, h, w):
    """For a video chunk, every input host_fill builds is prepare_host_inputs' (before its padding), bit for bit, with
    the float32 checkpoint weight and the bf16 one the model loads."""
    pixel_values, grid_thws = random_patches(config, [(t, h, w)], seed=t * 1000 + h)
    n = t * h * w
    for weight in (fill_weight, fill_weight.to(torch.bfloat16)):
        expected = host_prep.prepare_host_inputs(config, weight, pixel_values, grid_thws)
        assert expected["logical_n"] == n and expected["frames"] == t
        for dtype in (torch.bfloat16, torch.float32):
            from_values = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
            host_fill.patch_values_into(from_values, pixel_values, h, w, config, t)
            assert torch.equal(from_values, expected["patches"][:n].to(dtype)), f"patch_values_into, {dtype}"
        table = host_fill.PosEmbedTable(weight, config)
        assert torch.equal(table.window_rows(h, w, t), expected["pos_emb"][:n].float()), weight.dtype
    cos, sin = host_fill.rope_window_rows(config, h, w, t)
    assert torch.equal(cos, expected["cos"][:n]) and torch.equal(sin, expected["sin"][:n])


@pytest.mark.parametrize("t,h,w", FILL_VIDEO_GRIDS, ids=[f"{t}x{h}x{w}" for t, h, w in FILL_VIDEO_GRIDS])
def test_normalized_patches_into_for_video(config, t, h, w):
    """A chunk's uint8 frames [t, H, W, 3] normalized straight into the rows: prepare_host_inputs' patches of the same
    frames, bit for bit, in bf16 and float32."""
    frames = np.random.default_rng(t * 1000 + h).integers(0, 256, (t, h * 14, w * 14, 3), dtype=np.uint8)
    pixel_values, grid_thws = image_prep.pixels_to_patches(frames, config)
    weight = torch.zeros(64, 64, config.hidden_size)
    expected = host_prep.prepare_host_inputs(config, weight, pixel_values, grid_thws)["patches"]
    n = t * h * w
    for dtype in (torch.bfloat16, torch.float32):
        rows = torch.zeros(n, config.padded_patch_dim, dtype=dtype)
        host_fill.normalized_patches_into(rows, frames, config)
        assert torch.equal(rows, expected[:n].to(dtype)), dtype


def test_pos_embed_table_falls_back_for_other_weights(config):
    """A weight the batched interpolation cannot take (non-contiguous here) goes through pos_embeds itself."""
    weight = torch.randn(config.hidden_size, 64, 64).permute(1, 2, 0)
    table = host_fill.PosEmbedTable(weight, config)
    assert table.batch is None
    expected = host_prep.to_window_order(
        host_prep.pos_embeds(weight, 6, 20, config.pos_emb_interpolation_mode), 6, 20, config.merge_kernel_size
    )
    assert torch.equal(table.window_rows(6, 20), expected)
