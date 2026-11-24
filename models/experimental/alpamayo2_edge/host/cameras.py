# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The driving profile's cameras: frames per observation, pixel budgets and prompt names.

Camera ids are upstream's: 0 cross left, 1 front wide, 2 cross right, 3 rear left,
5 rear right, 6 front tele; the profile has no camera 4.
"""

# Frames per observation, in the order the prompt lists the cameras.
CAMERA_FRAME_COUNTS = {0: 3, 1: 5, 2: 3, 3: 3, 5: 3, 6: 5}
# (min, max) pixels per frame: the two front cameras get twice the others' budget.
CAMERA_PIXEL_BOUNDS = {
    camera: (163840, 196608) if camera in (1, 6) else (81920, 98304) for camera in CAMERA_FRAME_COUNTS
}
# The names the checkpoint was trained with; the cross cameras are named front left and right.
CAMERA_NAMES = {
    0: "Front left camera",
    1: "Front camera",
    2: "Front right camera",
    3: "Rear left camera",
    5: "Rear right camera",
    6: "Front telephoto camera",
}
