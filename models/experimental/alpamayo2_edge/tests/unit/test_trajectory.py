# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The trajectory decoder on simulated ego histories: against upstream (``upstream_trajectory.py``),
and against closed forms where the actions make the motion simple."""

import math

import pytest
import torch

from models.experimental.alpamayo2_edge.config import ActionSpaceConfig
from models.experimental.alpamayo2_edge.host.trajectory import action_to_trajectory, course_offset, t0_state, yaw
from models.experimental.alpamayo2_edge.tests.unit import trajectory_scenarios as scenarios
from models.experimental.alpamayo2_edge.tests.unit import upstream_trajectory as upstream

# The checkpoint's action space; the rest is ActionSpaceConfig's defaults.
CONFIG = ActionSpaceConfig(
    accel_mean=0.02902694707164455,
    accel_std=0.6810426736454882,
    curvature_mean=0.0002692167976330542,
    curvature_std=0.026148280660833106,
)
# The decoder solves in float64 as upstream does here, and returns float32 positions up to ~70 m.
POSITION_TOL_M, ANGLE_TOL_RAD, SPEED_TOL_MPS = 1e-5, 1e-6, 1e-7
# The speed fit's ridge and smoothing pull a steady speed this far, relative, from the true one.
FIT_BIAS = 1e-4


def history(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    return scenarios.history(**scenarios.SCENARIOS[name])


def physical_actions(accel: float, curvature: float) -> torch.Tensor:
    """Normalized actions ``[FUTURE_STEPS, 2]`` of a constant acceleration [m/s^2] and curvature [1/m]."""
    normalized = torch.tensor(
        [(accel - CONFIG.accel_mean) / CONFIG.accel_std, (curvature - CONFIG.curvature_mean) / CONFIG.curvature_std],
        dtype=torch.float64,
    )
    return normalized.expand(scenarios.FUTURE_STEPS, 2)


def wrapped(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


@pytest.mark.parametrize("name", upstream.EXPECTED)
def test_trajectory_matches_upstream(name):
    """t0 speed and course, and the decoded positions and yaws, as upstream decodes them."""
    xyz, rot = history(name)
    speed, course, samples = upstream.EXPECTED[name]
    v0, course0 = t0_state(xyz, rot, CONFIG)
    assert v0 == pytest.approx(speed, abs=SPEED_TOL_MPS), name
    assert course0 == pytest.approx(course, abs=ANGLE_TOL_RAD), name

    actions = scenarios.actions(list(upstream.EXPECTED).index(name))
    future_xyz, future_rot = action_to_trajectory(actions, xyz, rot, CONFIG)
    expected = torch.tensor(samples, dtype=torch.float64)
    indices = list(upstream.INDICES)
    torch.testing.assert_close(future_xyz[indices, :2].double(), expected[:, :2], rtol=0, atol=POSITION_TOL_M)
    torch.testing.assert_close(
        wrapped(yaw(future_rot[indices]).double() - expected[:, 2]),
        torch.zeros(len(indices), dtype=torch.float64),
        rtol=0,
        atol=ANGLE_TOL_RAD,
    )


def test_steady_cruise_keeps_its_speed_and_line():
    """No acceleration and no curvature after a straight cruise: x = v t, y = 0, yaw 0."""
    xyz, rot = history("cruise")
    future_xyz, future_rot = action_to_trajectory(physical_actions(0.0, 0.0), xyz, rot, CONFIG)
    t = torch.arange(1, scenarios.FUTURE_STEPS + 1, dtype=torch.float64) * scenarios.DT
    torch.testing.assert_close(future_xyz[:, 0].double(), 15.0 * t, rtol=FIT_BIAS, atol=0)
    assert float(future_xyz[:, 1:].abs().max()) < POSITION_TOL_M
    assert float(yaw(future_rot).abs().max()) < ANGLE_TOL_RAD


def test_constant_curvature_drives_a_circle():
    """A constant curvature at a steady speed after a straight cruise: the positions are the vertices of a
    regular polygon from the origin, tangent to x. Each trapezoidal step is the chord of its arc of the
    course, of the arc's direction but shortened by cos(turn / 2), so the polygon's circle is a little
    smaller than 1 / curvature."""
    curvature = 0.05
    xyz, rot = history("cruise")
    v0, _ = t0_state(xyz, rot, CONFIG)
    future_xyz, _ = action_to_trajectory(physical_actions(0.0, curvature), xyz, rot, CONFIG)
    turn = curvature * v0 * scenarios.DT
    expected_radius = v0 * scenarios.DT * math.cos(turn / 2) / (2 * math.sin(turn / 2))
    centre = torch.tensor([0.0, expected_radius], dtype=torch.float64)
    radius = torch.linalg.vector_norm(future_xyz[:, :2].double() - centre, dim=-1)
    torch.testing.assert_close(radius, torch.full_like(radius, expected_radius), rtol=0, atol=POSITION_TOL_M)


def test_wrapping_history_yaw_is_unwrapped():
    """A history that turns more than pi gives the speed of the drive, not of a yaw jump."""
    xyz, rot = history("u_turn_wrap")
    assert float(yaw(rot).diff().abs().max()) > math.pi, "the history's yaw must wrap"
    v0, _ = t0_state(xyz, rot, CONFIG)
    assert v0 == pytest.approx(5.0, rel=1e-2)


def test_reversing_keeps_a_small_course_offset():
    """Driving backwards, the chord points against the yaw; the course offset is still the sideslip's."""
    xyz, rot = history("reversing")
    v0, course0 = t0_state(xyz, rot, CONFIG)
    assert v0 == pytest.approx(-2.0, rel=1e-3)
    assert abs(course0) < 0.01


def test_course_offset_fades_out_at_low_speed():
    """Below the fade's start the course falls back to the yaw, though the chord has an offset."""
    xyz, rot = scenarios.history(speed=lambda t: 0.3 + 0 * t, curvature=lambda t: 0.1 + 0 * t, shift=5e-4)
    chord, chord_yaw = xyz[-1, :2] - xyz[-2, :2], yaw(rot[-2:]).mean()
    # The same chord over a far shorter time is fast enough not to fade.
    assert float(course_offset(chord, chord_yaw, chord_dt=1e-3)) != 0.0
    assert t0_state(xyz, rot, CONFIG)[1] == 0.0


def test_pose_error_offset_is_dropped():
    """A last history step that jumps sideways reads as a pose error, not a course."""
    xyz, rot = history("pose_glitch")
    assert t0_state(xyz, rot, CONFIG)[1] == 0.0
