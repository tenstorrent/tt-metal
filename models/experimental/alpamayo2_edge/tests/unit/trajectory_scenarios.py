# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ego histories of a simulated drive, for checking the trajectory decoder against upstream
(``upstream_trajectory.py``) and against closed forms.

Only torch, so the same histories can be built where upstream runs. A scenario gives the speed and the
curvature along the course over time; the drive integrates them finely, then samples the poses every
``DT``. The body yaw is the course plus a sideslip that grows with the lateral acceleration, as a real
rig's does, so the course and the yaw differ.
"""

import math

import torch

DT = 0.1
HISTORY_STEPS = 20
FUTURE_STEPS = 64
SUBSTEPS = 10
# Sideslip per lateral acceleration [rad per m/s^2] of the simulated rig.
SLIP_PER_LATERAL_ACCEL = 2.5e-3

# speed [m/s] and curvature [1/m] at time t [s] (t <= 0), plus optional pose defects: a lateral shift of
# the pose before t0 [m], and a pitch and roll [rad].
SCENARIOS = {
    "cruise": dict(speed=lambda t: 15.0 + 0 * t, curvature=lambda t: 0 * t),
    "left_arc": dict(speed=lambda t: 10.0 + 0 * t, curvature=lambda t: 0.02 + 0 * t),
    "right_accelerating": dict(speed=lambda t: 6.0 + 1.5 * t, curvature=lambda t: -0.04 + 0 * t),
    # The yaw turns more than pi over the history, so it wraps.
    "u_turn_wrap": dict(speed=lambda t: 5.0 + 0 * t, curvature=lambda t: 0.4 + 0 * t),
    "reversing": dict(speed=lambda t: -2.0 + 0 * t, curvature=lambda t: 0.05 + 0 * t),
    # Between the speeds where the course offset fades in.
    "creep": dict(speed=lambda t: 0.75 + 0 * t, curvature=lambda t: 0.1 + 0 * t),
    "pose_glitch": dict(speed=lambda t: 8.0 + 0 * t, curvature=lambda t: 0 * t, shift=0.1),
    "pitch_roll": dict(speed=lambda t: 12.0 + 0 * t, curvature=lambda t: -0.015 + 0 * t, pitch_roll=(0.02, -0.01)),
}


def rotations(yaw: torch.Tensor, pitch: float = 0.0, roll: float = 0.0) -> torch.Tensor:
    """``[T, 3, 3]`` rotations, yaw then pitch then roll."""
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
    yaw_rot = torch.stack([cos, -sin, zero, sin, cos, zero, zero, zero, one], -1).reshape(-1, 3, 3)
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    pitch_rot = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=yaw.dtype)
    roll_rot = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=yaw.dtype)
    return yaw_rot @ pitch_rot @ roll_rot


def history(speed, curvature, shift: float = 0.0, pitch_roll: tuple[float, float] = (0.0, 0.0)):
    """Positions ``[HISTORY_STEPS, 3]`` and rotations ``[HISTORY_STEPS, 3, 3]`` float64 in the t0 frame."""
    h = DT / SUBSTEPS
    t = torch.arange(-(HISTORY_STEPS - 1) * SUBSTEPS, 1, dtype=torch.float64) * h
    v, kappa = speed(t).double(), curvature(t).double()
    course = torch.cat([t.new_zeros(1), torch.cumsum(kappa * v * h, 0)[:-1]])
    x = torch.cat([t.new_zeros(1), torch.cumsum(v * torch.cos(course) * h, 0)[:-1]])
    y = torch.cat([t.new_zeros(1), torch.cumsum(v * torch.sin(course) * h, 0)[:-1]])
    yaw = course + SLIP_PER_LATERAL_ACCEL * kappa * v * v.abs()
    x, y, yaw = x[::SUBSTEPS], y[::SUBSTEPS], yaw[::SUBSTEPS]
    dx, dy = x - x[-1], y - y[-1]
    cos, sin = math.cos(yaw[-1]), math.sin(yaw[-1])
    xy = torch.stack([cos * dx + sin * dy, -sin * dx + cos * dy], -1)
    xy[-2, 1] += shift
    xyz = torch.cat([xy, torch.zeros_like(xy[:, :1])], -1)
    return xyz, rotations(yaw - yaw[-1], *pitch_roll)


def actions(index: int) -> torch.Tensor:
    """Normalized actions ``[FUTURE_STEPS, 2]`` of scenario ``index``, smooth and a few std wide."""
    k = torch.arange(FUTURE_STEPS, dtype=torch.float64)
    return torch.stack([1.5 * torch.sin(0.1 * k + index), 2.0 * torch.cos(0.07 * k + 0.5 * index)], -1)
