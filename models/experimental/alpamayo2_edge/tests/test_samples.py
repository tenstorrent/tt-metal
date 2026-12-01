# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""`validation/samples.py`: the camera frames `prepare_inputs.py` reads for the demo, and the straight ego history of
the synthetic sample and of `prepare_inputs.py`'s default."""

import numpy as np
from PIL import Image

import torch

from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.samples import CAMERA_FRAME_COUNTS, read_frames, straight_history


def _write_frames(directory, counts: dict[int, int], size=(4, 6)) -> None:
    for camera, count in counts.items():
        for index in range(count):
            # Capture times before the latest frame are negative when it is the epoch.
            t_ms = -100 * (count - 1 - index)
            pixels = np.full((*size, 3), camera * 10 + index, dtype=np.uint8)
            Image.fromarray(pixels).save(directory / f"cam{camera}_{t_ms}.png")


def test_read_frames(tmp_path):
    _write_frames(tmp_path, CAMERA_FRAME_COUNTS)
    (tmp_path / "notes.txt").write_text("not a frame")
    frames, cameras, timestamps_us = read_frames(tmp_path)

    total = sum(CAMERA_FRAME_COUNTS.values())
    assert frames.shape == (total, 1, 3, 4, 6)
    assert sorted(cameras.tolist()) == sorted(c for c, n in CAMERA_FRAME_COUNTS.items() for _ in range(n))
    for frame, camera, t_us in zip(frames, cameras.tolist(), timestamps_us.tolist()):
        index = CAMERA_FRAME_COUNTS[camera] - 1 + t_us // 100_000
        assert int(frame[0, 0, 0, 0]) == camera * 10 + index
    assert timestamps_us.min() == -100_000 * (max(CAMERA_FRAME_COUNTS.values()) - 1)


def test_read_frames_rejects_wrong_count(tmp_path, expect_error):
    _write_frames(tmp_path, {**CAMERA_FRAME_COUNTS, 0: 2})
    with expect_error(SystemExit, "frames per camera"):
        read_frames(tmp_path)


def test_read_frames_rejects_mixed_sizes(tmp_path, expect_error):
    _write_frames(tmp_path, CAMERA_FRAME_COUNTS)
    Image.fromarray(np.zeros((4, 8, 3), dtype=np.uint8)).save(tmp_path / "cam0_0.png")
    with expect_error(SystemExit, "one size"):
        read_frames(tmp_path)


def test_straight_history_matches_capture():
    """The 10 m/s history `synthetic_sample` uses is the one the official preparation of the capture received."""
    prepared = load(cases.INPUTS)[cases.SAMPLE_ASPECT]
    xyz, rot = straight_history(10.0, 0.1)
    torch.testing.assert_close(xyz[None], prepared["ego_history_xyz"], rtol=0, atol=0)
    torch.testing.assert_close(rot[None], prepared["ego_history_rot"], rtol=0, atol=0)
