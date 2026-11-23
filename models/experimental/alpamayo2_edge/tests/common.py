# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Settings and checks shared by the vision tower and language model tests.

The observation is one capture of every camera of the driving profile, at its frame count
and the camera resolution.
"""

from loguru import logger

from models.common.utility_functions import comp_pcc
from models.experimental.alpamayo2_edge.reference.preprocessing import CAMERA_FRAME_COUNTS

FRAME_HEIGHT, FRAME_WIDTH = 1080, 1920
CAMERAS = [camera for camera, count in CAMERA_FRAME_COUNTS.items() for _ in range(count)]
MODULE_PCC = 0.999


def assert_pcc(expected, actual, pcc: float):
    passed, message = comp_pcc(expected, actual, pcc)
    logger.info(f"PCC {message} (required {pcc})")
    assert passed, f"PCC {message} below {pcc}"
