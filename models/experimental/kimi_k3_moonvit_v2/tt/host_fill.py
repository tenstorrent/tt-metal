# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The per-image device inputs of `tests.host_prep.prepare_host_inputs`, built fast, rows in window order, unpadded.

`tests/host_prep.py` is the readable form, checked against the reference module; these functions produce the same
values (`tests/test_host_prep.py` compares them bit for bit) for `DeviceInput.write_rows` / `fill_rows`, which pad them
in place. What makes them fast:

  * Only the image's `h*w` rows are built: the padding to the bucket's rows is already zero in the staging buffers.
  * Patches go from uint8 pixels to normalized, window-ordered bf16 rows through a 256-entry table of the
    normalized values (`normalized_patches_into`), with no float copy of the image.
  * The 64x64 position table is interpolated as a batch of channel chunks (`channel_chunks`): torch runs the
    reference's single interpolation on one thread, and spreads a batch over its threads. Each chunk is
    channels-last, so it takes the same kernel and the same per-element arithmetic as the whole table.
  * RoPE cos and sin are sums of per-axis tables (`rope_window_rows`) instead of cos and sin evaluated per row.

The patch fill, the one done for every image, is split across a small thread pool and runs in numpy, which releases
the GIL. It avoids torch's own threads: from a pool thread, each torch op starts a thread team of its own.
"""

from __future__ import annotations

import functools
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from .image_prep import IMAGE_MEAN, IMAGE_STD
from .model_config import MoonViTConfig

# Channels per interpolation chunk: a multiple of every CPU vector width, so a chunk's channels-last kernel computes
# each value as the whole table's does.
POS_EMB_CHUNK = 64
# Smallest share of a fill worth a pool thread, in elements: a smaller fill runs inline.
MIN_TASK_ELEMENTS = 1 << 20
POOL_THREADS = min(8, os.cpu_count() or 1)

# Starts no thread until its first task.
_POOL = ThreadPoolExecutor(max_workers=POOL_THREADS, thread_name_prefix="moonvit-host")


def run_split(count: int, elements_each: int, work) -> None:
    """Run `work(start, stop)` over range(count) in pieces of at least MIN_TASK_ELEMENTS elements: inline when there
    is one piece, else on the pool."""
    tasks = max(1, min(count, POOL_THREADS, count * elements_each // MIN_TASK_ELEMENTS))
    if tasks == 1:
        work(0, count)
        return
    bounds = [count * i // tasks for i in range(tasks + 1)]
    for future in [_POOL.submit(work, a, b) for a, b in zip(bounds, bounds[1:])]:
        future.result()


def pos_embeds(weight: torch.Tensor, h: int, w: int, interpolation_mode: str) -> torch.Tensor:
    """(h*w, hidden): the position table at grid (h, w), as the reference adds it for one still image
    (`Learnable2DInterpPosEmbDivided_fixed`, `get_rope_shape`)."""
    if (h, w) == tuple(weight.shape[:-1]):
        return weight.flatten(end_dim=1)
    table = weight.permute(2, 0, 1).unsqueeze(0)  # (1, hidden, H, W)
    return F.interpolate(table, size=(h, w), mode=interpolation_mode).squeeze(0).permute(1, 2, 0).flatten(end_dim=1)


def time_embeds(dim: int, num_frames: int) -> torch.Tensor:
    """(num_frames, dim) float32: the reference's `time_weight` (`get_1d_sincos_pos_embed`), sin of each frame
    index times the frequencies in the first half, cos in the second. Computed for all `num_frames`
    (`config.pos_emb_time`) in numpy float32 as the reference does, so a slice of it is the reference's
    bit for bit. Not in the checkpoint: the reference builds it at init."""
    omega = np.arange(dim // 2, dtype=np.float32)
    omega /= dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("m,d->md", np.arange(num_frames, dtype=np.float32), omega)
    return torch.from_numpy(np.concatenate([np.sin(out), np.cos(out)], axis=1)).float()


def _window_view(x: torch.Tensor, h: int, w: int, merge_kernel_size: tuple[int, int]) -> torch.Tensor:
    """x [h*w, ...] in raster order -> view [h/kh, w/kw, kh, kw, ...]: indexed (window row, window col, row in window,
    col in window), i.e. window order when flattened (`tests.host_prep.window_order`)."""
    kh, kw = merge_kernel_size
    return x.view(h // kh, kh, w // kw, kw, *x.shape[1:]).transpose(1, 2)


@functools.cache
def _normalized_table(dtype: torch.dtype) -> np.ndarray:
    """The 256 normalized values of `image_prep.pixels_to_patches` ((v / 255.0 in float64, to float32) - mean) /
    std), cast to dtype, as numpy integers of dtype's width: one lookup per pixel gives the cast value, bit for
    bit."""
    values = (np.arange(256, dtype=np.uint8) / 255.0).astype(np.float32)
    values -= IMAGE_MEAN
    values *= 1.0 / IMAGE_STD
    return _as_numpy_bits(torch.from_numpy(values).to(dtype))


def _as_numpy_bits(x: torch.Tensor) -> np.ndarray:
    """A numpy view of x's memory as integers of its element width (numpy has no bfloat16)."""
    return x.view({2: torch.int16, 4: torch.int32}[x.element_size()]).numpy()


def normalized_patches_into(dst: torch.Tensor, pixels: np.ndarray, config: MoonViTConfig) -> None:
    """uint8 pixels [h*p, w*p, 3] (`image_prep.resize_image`), or a video chunk of t such frames [t, h*p, w*p, 3] ->
    dst[:, :patch_dim] (dst [t*h*w, >= patch_dim] of a 2- or 4-byte float dtype): the patches of
    `image_prep.pixels_to_patches`, flattened as `tests.host_prep.patch_rows`, in window order (each window's patches
    frame by frame) and cast to dst's dtype, bit for bit."""
    p = config.patch_size
    kh, kw = config.merge_kernel_size
    frames = pixels if pixels.ndim == 4 else pixels[None]
    t, h, w = frames.shape[0], frames.shape[1] // p, frames.shape[2] // p
    table = _normalized_table(dst.dtype)
    out = _as_numpy_bits(dst)[:, : config.patch_dim]
    rows_per_window_row = (w // kw) * t * kh * kw

    def work(i0: int, i1: int) -> None:
        # One window row of one frame per np.take: it copies its uint8 indices to intp first, and a copy of one window
        # row is small enough for the allocator to reuse freed memory. A copy of the whole share would be new memory on
        # every call.
        for i in range(i0, i1):
            # (window col, frame, kh, kw, c, py, px): the window order of this window row's rows
            dst_rows = out[i * rows_per_window_row : (i + 1) * rows_per_window_row].reshape(w // kw, t, kh, kw, 3, p, p)
            for f in range(t):
                # (kh, py, window col, kw, px, c) -> (window col, kh, kw, c, py, px)
                src = frames[f, i * kh * p : (i + 1) * kh * p].reshape(1, kh, p, w // kw, kw, p, 3)
                np.take(
                    table,
                    src.transpose(0, 3, 1, 4, 6, 2, 5),
                    out=dst_rows[None, :, f],
                    mode="clip",  # uint8 indices are always in range; "raise" would buffer the output
                )

    run_split(h // kh, rows_per_window_row * config.patch_dim, work)


def patch_values_into(
    dst: torch.Tensor, pixel_values: torch.Tensor, t: int, h: int, w: int, config: MoonViTConfig
) -> None:
    """`pixel_values` (t*h*w, 3, p, p), t frames one after another, each in raster order -> dst[:, :patch_dim] in
    window order (`tests.host_prep.window_order`), cast to dst's dtype."""
    kh, kw = config.merge_kernel_size
    pd = config.patch_dim
    # (frame, window row, row in window, window col, col in window) -> (window row, window col, frame, row, col)
    frames = pixel_values.reshape(t, h // kh, kh, w // kw, kw, pd).permute(1, 3, 0, 2, 4, 5)
    dst[:, :pd].view(h // kh, w // kw, t, kh, kw, pd).copy_(frames)


def channel_chunks(weight: torch.Tensor) -> torch.Tensor | None:
    """The (H, W, C) position table as a batch of channel chunks, (C / chunk, chunk, H, W), channels-last; None for a
    weight that cannot be cut this way, which `pos_embeds` interpolates whole.

    The reference permutes the contiguous (H, W, C) weight to (1, C, H, W), which is channels-last, so torch takes its
    channels-last kernel, which runs on one thread. The batch gets the same kernel and the same per-element arithmetic,
    but torch spreads it over its threads."""
    height, width, hidden = weight.shape
    if not weight.is_contiguous() or weight.dtype not in (torch.float32, torch.bfloat16) or hidden % POS_EMB_CHUNK:
        return None
    chunks = weight.view(height, width, hidden // POS_EMB_CHUNK, POS_EMB_CHUNK).permute(2, 3, 0, 1)
    return chunks.contiguous(memory_format=torch.channels_last)


def pos_embed_window_rows(config: MoonViTConfig, weight: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    """(t*h*w, hidden) float32, `tests.host_prep.grid_pos_embeds` in window order: each window's rows of one frame,
    plus each frame's time embedding for t > 1."""
    rows = _frame_window_rows(config, weight, h, w)
    if t == 1:
        return rows
    kh, kw = config.merge_kernel_size
    hidden = rows.shape[-1]
    out = torch.empty(h * w * t, hidden, dtype=torch.float32)
    torch.add(
        rows.view(-1, 1, kh * kw, hidden),
        time_embeds(hidden, config.pos_emb_time)[:t].view(1, t, 1, hidden),
        out=out.view(-1, t, kh * kw, hidden),
    )
    return out


def _frame_window_rows(config: MoonViTConfig, weight: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(h*w, hidden) float32: `pos_embeds` of one frame in window order."""
    hidden = weight.shape[-1]
    kh, kw = config.merge_kernel_size
    out = torch.empty(h * w, hidden, dtype=torch.float32)
    windows = out.view(h // kh, w // kw, kh, kw, hidden)
    mode = config.pos_emb_interpolation_mode
    # A grid of the table's own size is not interpolated.
    batch = None if (h, w) == tuple(weight.shape[:-1]) else channel_chunks(weight)
    if batch is None:
        windows.copy_(_window_view(pos_embeds(weight, h, w, mode), h, w, config.merge_kernel_size))
        return out
    chunks = F.interpolate(batch, size=(h, w), mode=mode)  # (C / chunk, chunk, h, w), channels-last
    k = hidden // POS_EMB_CHUNK
    # Memory (chunk index, y, x, channel) -> (window row, window col, row in window, col in window, chunk, channel)
    by_pixel = chunks.permute(0, 2, 3, 1).view(k, h // kh, kh, w // kw, kw, POS_EMB_CHUNK)
    windows.view(h // kh, w // kw, kh, kw, k, POS_EMB_CHUNK).copy_(by_pixel.permute(1, 3, 2, 4, 0, 5))
    return out


@functools.cache
def _rope_axis_tables(config: MoonViTConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """cos_x, sin_x, cos_y, sin_y [max_side_patches, head_dim] float32: `tests.host_prep.rope_cos_sin`'s lanes for the
    column (x) or the row (y) at each position, zero in the other axis' lanes, so a row's table is cos_x[x] +
    cos_y[y]."""
    dim = config.head_dim
    # As rope_cos_sin computes them, so the angles are the same float32 products.
    freqs = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 4)[: dim // 4].float() / dim))
    angles = torch.outer(torch.arange(config.max_side_patches).float(), freqs)  # (side, head_dim/4)
    lanes = torch.arange(dim)
    freq_of_lane, axis_of_lane = lanes // 4, (lanes // 2) % 2  # lane l: pair l // 2, which is (freq, axis)
    tables = []
    for axis in (0, 1):
        for fn in (torch.cos, torch.sin):
            t = fn(angles)[:, freq_of_lane]
            t[:, axis_of_lane != axis] = 0.0
            tables.append(t)
    return tuple(tables)


def rope_window_rows(config: MoonViTConfig, t: int, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin (t*h*w, head_dim) float32 in window order: `tests.host_prep.rope_tables` without the padding.

    Window order (window row i, window col j, frame f, row a, col b in the window) puts patch (y, x) =
    (kh*i + a, kw*j + b) of frame f there, and RoPE has no time axis, so each table is a broadcast sum over (i, a)
    and (j, b), the same for every frame: one pass, exact, as one of the two terms of every lane is zero."""
    kh, kw = config.merge_kernel_size
    d = config.head_dim
    cos_x, sin_x, cos_y, sin_y = _rope_axis_tables(config)
    cos, sin = (
        (y[:h].view(h // kh, 1, 1, kh, 1, d) + x[:w].view(1, w // kw, 1, 1, kw, d))
        .expand(h // kh, w // kw, t, kh, kw, d)
        .reshape(t * h * w, d)
        for x, y in ((cos_x, cos_y), (sin_x, sin_y))
    )
    return cos, sin
