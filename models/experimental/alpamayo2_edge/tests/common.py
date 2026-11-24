# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Settings, inputs and checks shared by the vision tower and language model tests.

The observation is one capture of every camera of the driving profile, at its frame count
and the camera resolution, as random frames: a car driving straight on, seeing noise.
"""

from functools import lru_cache

import torch
from loguru import logger

from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.reference.preprocessing import CAMERA_FRAME_COUNTS
from models.experimental.alpamayo2_edge.reference.prompt import Observation

FRAME_HEIGHT, FRAME_WIDTH = 1080, 1920
# Camera by camera, oldest frame first: the order the prompt lists the frames in.
CAMERAS = [camera for camera, count in CAMERA_FRAME_COUNTS.items() for _ in range(count)]
# Capture times before the newest frame of the driving profile, for cameras with five and three frames.
FRAME_OFFSETS_US = {5: [-2_000_000, -1_000_000, -500_000, -100_000, 0], 3: [-1_000_000, -100_000, 0]}
HISTORY_STEPS, HISTORY_STEP_S, SPEED_MPS = 20, 0.1, 10.0
NAV_TEXT = "Continue straight."
MODULE_PCC = 0.999


@lru_cache
def driving_observation() -> Observation:
    generator = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (len(CAMERAS), 3, FRAME_HEIGHT, FRAME_WIDTH), dtype=torch.uint8, generator=generator)
    timestamps = [offset for count in CAMERA_FRAME_COUNTS.values() for offset in FRAME_OFFSETS_US[count]]
    history = torch.zeros(HISTORY_STEPS, 3)
    history[:, 0] = torch.arange(1 - HISTORY_STEPS, 1) * SPEED_MPS * HISTORY_STEP_S
    return Observation(
        frames=frames,
        cameras=torch.tensor(CAMERAS),
        timestamps_us=torch.tensor(timestamps),
        ego_history_xyz=history,
        nav_text=NAV_TEXT,
    )


def assert_pcc(expected, actual, pcc: float):
    passed, message = comp_pcc(expected, actual, pcc)
    logger.info(f"PCC {message} (required {pcc})")
    assert passed, f"PCC {message} below {pcc}"
