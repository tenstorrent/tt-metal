# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host math of the Alpamayo 2 Edge action path, checked against the official model's capture.

Follows the official package: the Fourier features of the per-waypoint action input projection
(`action_in_proj.py`), the Euler flow-matching sampler's times (`diffusion/flow_matching.py`), and the course-heading
unicycle decoder (`action_space/unicycle_accel_curvature{,_course}.py`, `action_space/utils.py`,
`geometry/rotation.py`). The TT model builds its flow's inputs with the Fourier frequencies and flow times here, and
decodes its actions with `action_to_traj`.
"""

import math

import torch

from models.experimental.alpamayo2_edge.common.config import ActionConfig

# ---------------------------------------------------------------------------------------------------------------------
# Action input projection
# ---------------------------------------------------------------------------------------------------------------------


def fourier_freqs(dim: int, max_freq: float) -> torch.Tensor:
    """`dim // 2` log-spaced frequencies in [1, max_freq], in turns per unit. The checkpoint does not store them; they
    are rebuilt from the config."""
    return torch.logspace(0, math.log10(max_freq), steps=dim // 2)


def fourier_features(x: torch.Tensor, dim: int, max_freq: float) -> torch.Tensor:
    """x [...] -> [..., dim]: [sin | cos] * sqrt(2) at `fourier_freqs(dim, max_freq)`."""
    arg = x[..., None] * fourier_freqs(dim, max_freq) * 2 * torch.pi
    return math.sqrt(2) * torch.cat((arg.sin(), arg.cos()), dim=-1)


def flow_times(steps: int) -> torch.Tensor:
    """The Euler steps' start times and the end time, [steps + 1] fp32 from `linspace(0, 1)`: the step sizes are not
    exactly 1 / steps, as in `FlowMatching._euler`."""
    return torch.linspace(0.0, 1.0, steps + 1)


# ---------------------------------------------------------------------------------------------------------------------
# Course-heading unicycle action space (decode only)
# ---------------------------------------------------------------------------------------------------------------------

# Course offset fade-in speeds [m/s] and the bound on a raw course offset [rad], from the course action space.
_COURSE_FADE_MPS = (0.5, 1.0)
_COURSE_OFFSET_LIMIT_RAD = 0.05


def _unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    d = torch.diff(phi, dim=-1)
    d = torch.atan2(torch.sin(d), torch.cos(d))
    start = phi[..., :1]
    return torch.cat((start, start + d.cumsum(dim=-1)), dim=-1)


def _so3_to_yaw(rot: torch.Tensor) -> torch.Tensor:
    return torch.atan2(rot[..., 1, 0], rot[..., 0, 0])


def _yaw_to_so3(yaw: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    rot2 = torch.stack([torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2)
    top = torch.cat([rot2, torch.zeros_like(rot2[..., :1])], dim=-1)
    bottom = torch.tensor([0.0, 0.0, 1.0], dtype=yaw.dtype, device=yaw.device).repeat(rot2.shape[:-2] + (1, 1))
    return torch.cat([top, bottom], dim=-2)


def _third_order_dtd(n: int, lead: tuple, lam: float, dt: float, dtype: torch.dtype, device) -> torch.Tensor:
    """lam / dt^6 * D3^T D3 for the third-order difference operator D3 over n samples."""
    d3 = torch.zeros(*lead, max(n - 3, 0), n, dtype=dtype, device=device)
    rows = torch.arange(max(n - 3, 0), device=device)
    for k, c in enumerate((-1.0, 3.0, -3.0, 1.0)):
        d3[..., rows, rows + k] = c
    return lam / dt**6 * torch.einsum("...ij,...ik->...jk", d3, d3)


def _history_speed(dxy: torch.Tensor, theta: torch.Tensor, dt: float, v_lambda: float, v_ridge: float) -> torch.Tensor:
    """Least-squares speeds at the N + 1 history poses from trapezoidal motion along `theta`, jerk-smoothed."""
    *lead, n, _ = dxy.shape
    a = torch.zeros(*lead, 2 * n, n + 1, dtype=dxy.dtype, device=dxy.device)
    b = (2 / dt * dxy).flatten(start_dim=-2)
    cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
    cos_rows = 2 * torch.arange(n, device=dxy.device)
    cols = torch.arange(n, device=dxy.device)
    a[..., cos_rows, cols] = cos_theta[..., :-1]
    a[..., cos_rows, cols + 1] = cos_theta[..., 1:]
    a[..., cos_rows + 1, cols] = sin_theta[..., :-1]
    a[..., cos_rows + 1, cols + 1] = sin_theta[..., 1:]
    ata = torch.einsum("...ij,...ik->...jk", a, a)
    rhs = torch.einsum("...ij,...i->...j", a, b)
    ridge = v_ridge * torch.eye(n + 1, dtype=dxy.dtype, device=dxy.device).expand(*lead, n + 1, n + 1)
    lhs = ata + _third_order_dtd(n + 1, tuple(lead), v_lambda, dt, dxy.dtype, dxy.device) + ridge
    return torch.cholesky_solve(rhs.unsqueeze(-1), torch.linalg.cholesky(lhs)).squeeze(-1)


def _course_minus_yaw(step: torch.Tensor, yaw: torch.Tensor, step_dt: float) -> torch.Tensor:
    """Course minus body yaw over the displacement `step` (modulo pi), zeroed past the bound and faded in with speed."""
    forward_axis = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
    left_axis = torch.stack((-yaw.sin(), yaw.cos()), dim=-1)
    forward = (step * forward_axis).sum(dim=-1)
    lateral = (step * left_axis).sum(dim=-1)
    # Reversing flips both components; folding the forward sign into the lateral one keeps the angle modulo pi.
    offset = torch.atan2(lateral * forward.sign(), forward.abs())
    offset = offset.masked_fill(offset.abs() > _COURSE_OFFSET_LIMIT_RAD, 0.0)
    fade_start, fade_end = _COURSE_FADE_MPS
    speed = step.norm(dim=-1) / step_dt
    return offset * ((speed - fade_start) / (fade_end - fade_start)).clamp(0.0, 1.0)


def estimate_t0_states(
    hist_xyz: torch.Tensor, hist_rot: torch.Tensor, acfg: ActionConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Speed [m/s] and course [rad, relative to the t0 rig yaw] at t0 from >= 2 history poses."""
    if hist_xyz.shape[-2] < 2:
        raise ValueError(f"the course-heading action space needs at least 2 history poses, got {hist_xyz.shape[-2]}")
    xy = hist_xyz[..., :2]
    theta = _unwrap_angle(_so3_to_yaw(hist_rot))
    v = _history_speed(xy[..., 1:, :] - xy[..., :-1, :], theta, acfg.dt, acfg.v_lambda, acfg.v_ridge)
    last_yaw = _unwrap_angle(_so3_to_yaw(hist_rot[..., -2:, :, :]))
    course = _course_minus_yaw(xy[..., -1, :] - xy[..., -2, :], last_yaw.mean(dim=-1), acfg.dt)
    return v[..., -1], course


def action_to_traj(
    actions: torch.Tensor, hist_xyz: torch.Tensor, hist_rot: torch.Tensor, acfg: ActionConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized (accel, curvature) actions [..., N, 2] -> future xyz [..., N, 3] and rotations [..., N, 3, 3].

    `hist_xyz` [..., T_hist, 3] and `hist_rot` [..., T_hist, 3, 3] are the ego history in the t0 rig frame. The
    unicycle integrates along the course; the rotations carry the course plus a sideslip anchored at t0.
    """
    # The upstream action space stores these as fp32 buffers, so fp64 decoding also uses the fp32-rounded values.
    accel_mean, accel_std, kappa_mean, kappa_std = (
        torch.tensor(value, device=actions.device)
        for value in (acfg.accel_mean, acfg.accel_std, acfg.curvature_mean, acfg.curvature_std)
    )
    accel = actions[..., 0] * accel_std + accel_mean
    kappa = actions[..., 1] * kappa_std + kappa_mean

    v0, theta0 = estimate_t0_states(hist_xyz, hist_rot, acfg)
    dt = acfg.dt
    velocity = torch.cat([v0.unsqueeze(-1), v0.unsqueeze(-1) + torch.cumsum(accel * dt, dim=-1)], dim=-1)
    theta = torch.cat(
        [
            theta0.unsqueeze(-1),
            theta0.unsqueeze(-1)
            + (kappa * velocity[..., :-1] * dt).cumsum(dim=-1)
            + torch.cumsum(kappa * accel * (0.5 * dt**2), dim=-1),
        ],
        dim=-1,
    )
    half_dt = 0.5 * dt
    x = (
        torch.zeros_like(v0).unsqueeze(-1)
        + torch.cumsum(velocity[..., :-1] * torch.cos(theta[..., :-1]) * half_dt, dim=-1)
        + torch.cumsum(velocity[..., 1:] * torch.cos(theta[..., 1:]) * half_dt, dim=-1)
    )
    y = (
        torch.zeros_like(v0).unsqueeze(-1)
        + torch.cumsum(velocity[..., :-1] * torch.sin(theta[..., :-1]) * half_dt, dim=-1)
        + torch.cumsum(velocity[..., 1:] * torch.sin(theta[..., 1:]) * half_dt, dim=-1)
    )
    xyz = torch.zeros(*hist_xyz.shape[:-2], acfg.n_waypoints, 3, dtype=hist_xyz.dtype, device=hist_xyz.device)
    xyz[..., 0] = x
    xyz[..., 1] = y
    xyz[..., 2] = hist_xyz[..., -1:, 2]

    lateral_accel = velocity * torch.gradient(theta, spacing=dt, dim=-1)[0]
    slip_change = acfg.slip_gradient * (lateral_accel - lateral_accel[..., :1])
    yaw = theta - theta0.unsqueeze(-1) + slip_change
    return xyz, _yaw_to_so3(yaw[..., 1:])
