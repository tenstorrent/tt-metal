# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The expert's actions decoded into a trajectory on the host.

Follows ``UnicycleAccelCurvatureCourseActionSpace.action_to_traj`` in NVlabs ``alpamayo2-edge``. The
speed and course at t0 come from the ego history; the actions, normalized acceleration and
curvature per step, integrate a unicycle along the course from there, trapezoidal in position. The
decoded rotations are the course plus a sideslip that follows the lateral acceleration from its value
at t0, so the yaw is zero at t0 and continuous with the history.

The history's poses are ``dt`` apart, the action space's step, as upstream assumes and as its driving
data samples them.
"""

from dataclasses import dataclass

import torch

from models.experimental.alpamayo2_edge.config import ActionSpaceConfig
from models.experimental.alpamayo2_edge.host.generation import Generation

# The course offset fades in linearly between these chord speeds [m/s]; below them a chord's direction
# is egomotion noise and the course falls back to the yaw.
COURSE_FADE_START_MPS, COURSE_FADE_END_MPS = 0.5, 1.0
# A raw course offset above this [rad] is taken as a pose error and set to zero.
MAX_COURSE_OFFSET_RAD = 0.05


@dataclass
class Plan:
    """A planned trajectory: the chain of thought that conditions it, the expert's actions ``[N, 2]``, and the
    positions ``[N, 3]`` and rotations ``[N, 3, 3]`` of the ``N`` future steps in the t0 frame."""

    chain_of_thought: Generation
    actions: torch.Tensor
    xyz: torch.Tensor
    rotations: torch.Tensor


def unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    """``phi`` ``[..., T]`` with each step's change brought into ``[-pi, pi]``."""
    steps = torch.diff(phi, dim=-1)
    steps = torch.atan2(torch.sin(steps), torch.cos(steps))
    return torch.cat([phi[..., :1], phi[..., :1] + torch.cumsum(steps, dim=-1)], dim=-1)


def yaw(rotations: torch.Tensor) -> torch.Tensor:
    """Yaw ``[...]`` of rotations ``[..., 3, 3]`` in xyz order."""
    return torch.atan2(rotations[..., 1, 0], rotations[..., 0, 0])


def course_offset(chord_xy: torch.Tensor, chord_yaw: torch.Tensor, chord_dt: float) -> torch.Tensor:
    """Course minus body yaw along a position chord ``[..., 2]`` over ``chord_dt``, taken modulo pi so a
    reversing ego gets the same small offset, and faded to zero at low speed."""
    cos_yaw, sin_yaw = torch.cos(chord_yaw), torch.sin(chord_yaw)
    along = cos_yaw * chord_xy[..., 0] + sin_yaw * chord_xy[..., 1]
    across = cos_yaw * chord_xy[..., 1] - sin_yaw * chord_xy[..., 0]
    offset = torch.atan2(across * torch.sign(along), along.abs())
    offset = torch.where(offset.abs() > MAX_COURSE_OFFSET_RAD, torch.zeros_like(offset), offset)
    speed = torch.linalg.vector_norm(chord_xy, dim=-1) / chord_dt
    fade = (speed - COURSE_FADE_START_MPS) / (COURSE_FADE_END_MPS - COURSE_FADE_START_MPS)
    return offset * fade.clamp(min=0.0, max=1.0)


def history_speeds(dxy: torch.Tensor, heading: torch.Tensor, config: ActionSpaceConfig) -> torch.Tensor:
    """Speeds ``[T]`` at the history's poses from its steps ``dxy`` ``[T - 1, 2]`` and headings ``[T]``: the
    least-squares fit of trapezoidal steps ``dxy_t = dt / 2 * (v_t u_t + v_t+1 u_t+1)``. ``v_lambda``
    weighs the squared third derivative of the speed, its third difference over ``dt**3``; ``v_ridge``
    its size, which keeps the system positive definite."""
    steps, dt = dxy.shape[0], config.dt
    poses = steps + 1
    units = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)  # [T, 2]
    a = torch.zeros(steps, 2, poses, dtype=dxy.dtype)
    rows = torch.arange(steps)
    a[rows, :, rows] = units[:-1]
    a[rows, :, rows + 1] = units[1:]
    a = a.reshape(2 * steps, poses)
    b = (2 / dt * dxy).reshape(-1)
    third = torch.zeros(max(poses - 3, 0), poses, dtype=dxy.dtype)
    rows = torch.arange(third.shape[0])
    for offset, weight in enumerate((-1.0, 3.0, -3.0, 1.0)):
        third[rows, rows + offset] = weight
    lhs = a.T @ a + config.v_lambda / dt**6 * third.T @ third + config.v_ridge * torch.eye(poses, dtype=dxy.dtype)
    return torch.cholesky_solve((a.T @ b)[:, None], torch.linalg.cholesky(lhs))[:, 0]


def t0_state(history_xyz: torch.Tensor, history_rot: torch.Tensor, config: ActionSpaceConfig) -> tuple[float, float]:
    """Speed and course at t0, the history's last pose, relative to its yaw; ``[T, 3]``, ``[T, 3, 3]`` in the
    t0 frame, ``config.dt`` apart, ``T`` >= 2. The course is the last step's direction advanced by half the
    last yaw step."""
    assert history_xyz.shape[0] >= 2, "the course at t0 needs two history poses"
    history_xyz, history_rot = history_xyz.double(), history_rot.double()
    heading = unwrap_angle(yaw(history_rot))
    speed = history_speeds(history_xyz[1:, :2] - history_xyz[:-1, :2], heading, config)[-1]
    course = course_offset(history_xyz[-1, :2] - history_xyz[-2, :2], heading[-2:].mean(), config.dt)
    return float(speed), float(course)


def action_to_trajectory(
    actions: torch.Tensor, history_xyz: torch.Tensor, history_rot: torch.Tensor, config: ActionSpaceConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions ``[N, 3]`` and rotations ``[N, 3, 3]`` of the ``N`` future steps, in the t0 frame, from the
    expert's actions ``[N, 2]`` (normalized acceleration and curvature)."""
    v0, course0 = t0_state(history_xyz, history_rot, config)
    actions = actions.double()
    accel = actions[:, 0] * config.accel_std + config.accel_mean
    curvature = actions[:, 1] * config.curvature_std + config.curvature_mean
    dt = config.dt
    speed = torch.cat([torch.tensor([v0], dtype=actions.dtype), v0 + torch.cumsum(accel * dt, dim=0)])  # [N + 1]
    course = course0 + torch.cat(
        [
            torch.zeros(1, dtype=actions.dtype),
            torch.cumsum(curvature * speed[:-1] * dt, dim=0) + torch.cumsum(curvature * accel * 0.5 * dt**2, dim=0),
        ]
    )  # [N + 1]
    x = torch.cumsum((speed[:-1] * torch.cos(course[:-1]) + speed[1:] * torch.cos(course[1:])) * 0.5 * dt, dim=0)
    y = torch.cumsum((speed[:-1] * torch.sin(course[:-1]) + speed[1:] * torch.sin(course[1:])) * 0.5 * dt, dim=0)
    xyz = torch.stack([x, y, torch.full_like(x, float(history_xyz[-1, 2]))], dim=-1)

    lateral_accel = speed * torch.gradient(course, spacing=dt)[0]
    body_yaw = course - course0 + config.slip_gradient * (lateral_accel - lateral_accel[0])
    cos, sin = torch.cos(body_yaw[1:]), torch.sin(body_yaw[1:])
    rotations = torch.zeros(x.shape[0], 3, 3, dtype=actions.dtype)
    rotations[:, 0, 0], rotations[:, 0, 1], rotations[:, 1, 0], rotations[:, 1, 1] = cos, -sin, sin, cos
    rotations[:, 2, 2] = 1.0
    return xyz.float(), rotations.float()
