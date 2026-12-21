# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Driving samples in the official format, for the scripts in the capture environment: the seeded synthetic sample
of the capture, and camera frames read from disk for `prepare_inputs.py`; and prepared inputs as a stream's prompts
(`stream_tick`), for the demo and the tests. Free of the official package, so tt-metal's environment tests it."""

import dataclasses
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.experimental.alpamayo2_edge.common.inputs import ModelInputs

# Frames per camera id of the driving profile: 5 from the front and telephoto cameras, 3 from the other four.
CAMERA_FRAME_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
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
    for camera, count in CAMERA_FRAME_COUNTS.items():
        offsets = [-2_000_000, -1_000_000, -500_000, -100_000, 0] if count == 5 else [-1_000_000, -100_000, 0]
        cameras += [camera] * count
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


def stream_tick(inputs: ModelInputs, tick: int) -> tuple[ModelInputs, list[tuple[int, int]]]:
    """``inputs`` as a stream's prompt at ``tick``, with a (camera index, capture) key per frame.

    The inputs list each camera's frames together, in ``CAMERA_FRAME_COUNTS`` order, at one grid per camera; the
    prompt keeps its text and grids. At each tick every camera's frames move one capture on, so a tick after the
    first brings one new frame per camera. Each capture gets its own random pixels, at the inputs' scale and drawn
    from its key, so a key always names the same pixels and no capture resembles the one whose slot it takes.
    """
    grids = inputs.image_grid_thw.split(list(CAMERA_FRAME_COUNTS.values()))
    assert all((g == g[0]).all() for g in grids), "the inputs list each camera's frames together"
    mean, std = inputs.patches.mean(), inputs.patches.std()
    frames, keys = [], []
    for camera_index, (grid, count) in enumerate(zip(grids, CAMERA_FRAME_COUNTS.values())):
        shape = (int(grid[0].prod()), inputs.patches.shape[-1])
        for capture in range(tick, tick + count):
            generator = torch.Generator().manual_seed(camera_index * 1_000_003 + capture)
            frames.append(torch.randn(shape, generator=generator, dtype=inputs.patches.dtype) * std + mean)
            keys.append((camera_index, capture))
    return dataclasses.replace(inputs, patches=torch.cat(frames)), keys
