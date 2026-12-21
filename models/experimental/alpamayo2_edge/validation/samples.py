# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Driving samples in the official format, for the scripts in the capture environment: the seeded synthetic sample
of the capture, and camera frames read from disk for `prepare_inputs.py`; and prepared inputs as a stream's prompts
(`stream_tick`), for the demo and the tests. Free of the official package, so tt-metal's environment tests it."""

import dataclasses
import re
import sys
from collections import Counter
from collections.abc import Collection, Hashable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.experimental.alpamayo2_edge.common.inputs import ModelInputs

# Frames per camera id of the driving profile: 5 from the front and telephoto cameras, 3 from the other four.
CAMERA_FRAME_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
# Each camera's frames of a prompt, oldest first, as offsets in microseconds from its newest frame.
CAMERA_FRAME_OFFSETS_US = {
    camera: (-2_000_000, -1_000_000, -500_000, -100_000, 0) if count == 5 else (-1_000_000, -100_000, 0)
    for camera, count in CAMERA_FRAME_COUNTS.items()
}
# The cameras capture at 10 Hz, in step with one another.
CAPTURE_PERIOD_US = 100_000
HISTORY_STEPS = 20

_FRAME_NAME = re.compile(r"cam(\d+)_(-?\d+)\.png")


def straight_history(speed_mps: float, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """[20, 3] xyz and [20, 3, 3] rotations, `dt` seconds apart, of a car driving straight along +x at `speed_mps` and
    ending at the origin."""
    xyz = torch.zeros(HISTORY_STEPS, 3)
    xyz[:, 0] = torch.arange(-(HISTORY_STEPS - 1), 1, dtype=torch.float32) * (speed_mps * dt)
    return xyz, torch.eye(3).expand(HISTORY_STEPS, 3, 3).contiguous()


def synthetic_sample(seed: int, src_hw: tuple[int, int]) -> dict:
    """A driving sample in the official format with seeded uniform-noise images.

    22 camera-major frames (cameras 1 and 6 at -2, -1, -0.5, -0.1, 0 s; cameras 0, 2, 3, 5 at -1, -0.1, 0 s) and a
    straight 10 m/s ego history of 20 poses at 0.1 s steps, expressed in the ego frame at t0.
    """
    t0_us = 5_100_000
    cameras, timestamps = [], []
    for camera, offsets in CAMERA_FRAME_OFFSETS_US.items():
        cameras += [camera] * len(offsets)
        timestamps += [t0_us + offset for offset in offsets]
    generator = torch.Generator().manual_seed(seed)
    images = torch.randint(0, 256, (len(cameras), 1, 3, *src_hw), dtype=torch.uint8, generator=generator)
    xyz, rot = straight_history(10.0, 0.1)
    return {
        "image_frames": images,
        "camera_indices": torch.tensor(cameras, dtype=torch.int64),
        "absolute_timestamps": torch.tensor(timestamps, dtype=torch.int64),
        "ego_history_xyz": xyz[None],
        "ego_history_rot": rot[None],
        "nav_text": ["Continue straight."],
    }


def read_frames(directory: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N, 1, 3, H, W] uint8 frames, camera ids [N] and capture times in microseconds [N] of every
    `cam{id}_{t_ms}.png` in `directory`.

    Other files are skipped with a warning. The per-camera frame counts are checked before any image is decoded.
    """
    paths, cameras, timestamps_us = [], [], []
    for path in sorted(directory.iterdir()):
        match = _FRAME_NAME.fullmatch(path.name)
        if match is None:
            print(f"warning: skipping {path.name}, not a cam{{id}}_{{t_ms}}.png frame", file=sys.stderr)
            continue
        paths.append(path)
        cameras.append(int(match[1]))
        timestamps_us.append(int(match[2]) * 1000)
    counts = dict(sorted(Counter(cameras).items()))
    if counts != CAMERA_FRAME_COUNTS:
        raise SystemExit(f"{directory} must hold frames per camera {CAMERA_FRAME_COUNTS}, found {counts}")
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(torch.tensor(np.asarray(image.convert("RGB"))).permute(2, 0, 1))
    if len({frame.shape for frame in frames}) != 1:
        raise SystemExit(f"the frames in {directory} must all have one size")
    return (
        torch.stack(frames)[:, None].contiguous(),
        torch.tensor(cameras, dtype=torch.int64),
        torch.tensor(timestamps_us, dtype=torch.int64),
    )


def _nearest_in_order(targets: Sequence[int], candidates: Sequence[int]) -> list[int]:
    """One of the ascending ``candidates`` per ascending target, distinct and in order, of the least total distance
    from the targets; ties take the earlier candidates."""
    best = [[(0, ())] * (len(candidates) + 1)]
    for i, target in enumerate(targets, 1):
        row = [(float("inf"), ())] * (len(candidates) + 1)
        for j in range(i, len(candidates) + 1):
            cost, picks = best[i - 1][j - 1]
            take = (cost + abs(candidates[j - 1] - target), (*picks, candidates[j - 1]))
            row[j] = take if take[0] < row[j - 1][0] else row[j - 1]
        best.append(row)
    return list(best[-1][-1][1])


def select_captures(newest_us: int, offsets_us: Sequence[int], stored_us: Collection[int]) -> list[int]:
    """One camera's capture times for a prompt whose newest frame is ``newest_us``, one per offset in ``offsets_us``,
    which ascend to 0: ``newest_us``, and for the older offsets the stored captures nearest their times, distinct and
    in order. While the store holds fewer captures before ``newest_us`` than there are older offsets, as at a
    stream's start, the captures at the offsets' times.

    The stream ticks whenever the model is done, so its ticks skip captures, and a capture at an offset may be one no
    tick encoded. Listing a stored one in its place keeps a tick at one new frame per camera, and with it the
    prefill at one shape; the nearest stored capture is a tick's interval from the offset at most.

    Raises:
        ValueError: Offsets that do not ascend to 0.
    """
    *older, newest = offsets_us
    if newest != 0 or list(older) != sorted(set(older)) or any(offset >= 0 for offset in older):
        raise ValueError(f"offsets {list(offsets_us)} must ascend to 0")
    stored = sorted({t for t in stored_us if t < newest_us})
    targets = [newest_us + offset for offset in older]
    if len(stored) < len(targets):
        return [*targets, newest_us]
    return [*_nearest_in_order(targets, stored), newest_us]


def stream_tick(
    inputs: ModelInputs, time_us: int, stored_keys: Collection[Hashable] = ()
) -> tuple[ModelInputs, list[tuple[int, int]]]:
    """``inputs`` as a stream's prompt at ``time_us``, with a (camera index, capture time) key per frame.

    The inputs list each camera's frames together, in ``CAMERA_FRAME_COUNTS`` order, at one grid per camera; the
    prompt keeps its text and grids. Each camera's newest frame is its last capture by ``time_us``, and its other
    frames are the stored ones nearest ``CAMERA_FRAME_OFFSETS_US`` from it (``select_captures``) among
    ``stored_keys``, the model's ``stored_frame_keys``. Each capture gets its own random pixels, at the inputs'
    scale and drawn from its key, so a key always names the same pixels and no capture resembles the one whose slot
    it takes.
    """
    grids = inputs.image_grid_thw.split(list(CAMERA_FRAME_COUNTS.values()))
    assert all((g == g[0]).all() for g in grids), "the inputs list each camera's frames together"
    mean, std = inputs.patches.mean(), inputs.patches.std()
    newest = time_us // CAPTURE_PERIOD_US * CAPTURE_PERIOD_US
    frames, keys = [], []
    for camera_index, (grid, offsets) in enumerate(zip(grids, CAMERA_FRAME_OFFSETS_US.values())):
        shape = (int(grid[0].prod()), inputs.patches.shape[-1])
        stored = [capture for camera, capture in stored_keys if camera == camera_index]
        for capture in select_captures(newest, offsets, stored):
            seed = (camera_index * 1_000_003 + capture // CAPTURE_PERIOD_US) % 2**63
            generator = torch.Generator().manual_seed(seed)
            frames.append(torch.randn(shape, generator=generator, dtype=inputs.patches.dtype) * std + mean)
            keys.append((camera_index, capture))
    return dataclasses.replace(inputs, patches=torch.cat(frames)), keys
