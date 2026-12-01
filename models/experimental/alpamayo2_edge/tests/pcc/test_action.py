# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT action projections and flow loop against the official model's capture on one Blackhole P100.

The expert attends over the official model's teacher-forced prefix cache, as in `test_expert`, so the velocity and
the actions differ from the official ones only by the device action path. Every test reads sample 0 of the official
run.
"""

import pytest
import torch
from loguru import logger

from models.experimental.alpamayo2_edge.common.action import action_to_traj
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import PCC, pcc
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tests.conftest import P100_MESH
from models.experimental.alpamayo2_edge.tt.action import (
    TtActionInProj,
    TtActionOutProj,
    action_features,
    action_velocity_tt,
    sample_actions_tt,
)
from models.experimental.alpamayo2_edge.tt.expert import TtExpert
from models.experimental.alpamayo2_edge.validation import cases
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality

FLOW_NOISE = cases.FLOW_NOISE


@pytest.fixture(scope="module")
def in_proj_weights(model_dir):
    return load_weights(model_dir, "expert.action_in_proj.")


@pytest.fixture(scope="module")
def out_proj_weights(model_dir):
    return load_weights(model_dir, "expert.action_out_proj.")


def _timestep(cfg, step: int, batch: int) -> torch.Tensor:
    """Flow time of Euler step `step`, [B, 1, 1], as the official `FlowMatching._euler` passes it."""
    return torch.linspace(0.0, 1.0, cfg.action.steps + 1)[step].view(1, 1, 1).expand(batch, 1, 1)


def _tt_action(mesh_device, cfg, expert_weights, in_proj_weights, out_proj_weights):
    expert = TtExpert(cfg.expert, mesh_device=mesh_device, lm_num_layers=cfg.text.layers)
    expert.load_torch_state_dict(TtExpert.convert_state(expert_weights))
    in_proj = TtActionInProj(cfg.action, cfg.expert.hidden, mesh_device=mesh_device)
    in_proj.load_torch_state_dict(in_proj_weights)
    out_proj = TtActionOutProj(cfg.expert.hidden, cfg.action.action_dim, mesh_device=mesh_device)
    out_proj.load_torch_state_dict(out_proj_weights)
    return expert, in_proj, out_proj


def test_action_features_rejects_bad_shapes(cfg, expect_error):
    n = cfg.action.n_waypoints
    with expect_error(ValueError, "expected 2 action dims"):
        action_features(torch.zeros(1, n, 3), torch.zeros(1, 1, 1), cfg.action)
    with expect_error(ValueError, "expected flow time"):
        action_features(torch.zeros(1, n, 2), torch.zeros(1, 1), cfg.action)


@P100_MESH
def test_in_proj(mesh_device, cfg, weights, in_proj_weights):
    captured = load(cases.BLOCKS, weights)["in_proj"]
    x, t, golden = captured["x"], captured["t"], captured["out"]
    assert torch.equal(t, _timestep(cfg, cases.IN_PROJ_STEP, x.shape[0]))
    features = action_features(x, t, cfg.action)
    # The host features are what the official projection feeds its trunk.
    torch.testing.assert_close(features, captured["features"], rtol=0, atol=1e-5)

    in_proj = TtActionInProj(cfg.action, cfg.expert.hidden, mesh_device=mesh_device)
    in_proj.load_torch_state_dict(in_proj_weights)
    tt_features = tensor.from_torch(features, device=mesh_device)
    out = tensor.to_torch(in_proj.forward(tt_features))

    logger.info(
        f"bf16 features PCC {pcc(features, tensor.to_torch(tt_features)) * 100:.4f} %, "
        f"in-proj PCC {pcc(golden, out) * 100:.4f} %"
    )
    assert out.shape == golden.shape
    assert_quality(golden, out, pcc=PCC, ccc=PCC)


@pytest.fixture
def checkpoint_only(weights):
    if weights != "checkpoint":
        pytest.skip(
            f"the flow of random weights is chaotic: a {FLOW_NOISE:.1%} per-step velocity error already moves the "
            "official model's own 10-step actions below the PCC floor (test_flow_sensitivity), so the closed loop "
            "would measure the weights, not the port"
        )


def test_flow_sensitivity(weights, cfg, official):
    """How far a small per-step velocity error moves the official model's own 10-step actions.

    The trained flow absorbs it; the random one is chaotic and decorrelates, which is why `test_actions_10_steps`
    runs on the checkpoint only. If the random case passes the floor, that skip can go.
    """
    perturbed = load(cases.SENSITIVITY, weights)
    flow_pcc = pcc(official["actions"][:1], perturbed["actions"][:1])
    logger.info(f"{weights}: {FLOW_NOISE:.1%} per-step velocity noise -> 10-step actions PCC {flow_pcc * 100:.4f} %")
    if weights == "checkpoint":
        assert flow_pcc > 0.999
    else:
        assert flow_pcc < PCC, "the random-weight flow is no longer chaotic; drop the skip in test_actions_10_steps"


@P100_MESH
@pytest.mark.timeout(1500)
def test_velocity_every_step(
    mesh_device, cfg, expert_setup, expert_weights, in_proj_weights, out_proj_weights, official
):
    """The TT velocity at each official Euler step's input, so a step's error cannot carry into the next."""
    cache, frame, prefix_len = expert_setup
    expert, in_proj, out_proj = _tt_action(mesh_device, cfg, expert_weights, in_proj_weights, out_proj_weights)
    velocities = []
    for step, (x, t) in enumerate(zip(official["flow_x"], official["flow_t"])):
        golden = official["flow_v"][step][:1]
        assert torch.equal(t[:1], _timestep(cfg, step, 1))
        v = action_velocity_tt(expert, in_proj, out_proj, cache=cache, frame=frame, x=x[:1], t=t[:1], acfg=cfg.action)
        logger.info(f"{prefix_len}-row prefix, step {step}: velocity PCC {pcc(golden, v) * 100:.4f} %")
        velocities.append(v)
    # Every step is measured and logged before the first failing one stops the test.
    for golden, v in zip(official["flow_v"], velocities):
        assert v.dtype == torch.float32
        assert v.shape == golden[:1].shape
        assert_quality(golden[:1], v, pcc=PCC, ccc=PCC)


@P100_MESH
@pytest.mark.timeout(1500)
def test_actions_10_steps(
    checkpoint_only,
    mesh_device,
    cfg,
    sample_inputs,
    expert_setup,
    expert_weights,
    in_proj_weights,
    out_proj_weights,
    official,
):
    inputs = sample_inputs
    acfg = cfg.action
    cache, frame, prefix_len = expert_setup
    noise = official["flow_x"][0][:1]
    golden = official["actions"][:1]

    expert, in_proj, out_proj = _tt_action(mesh_device, cfg, expert_weights, in_proj_weights, out_proj_weights)
    actions = sample_actions_tt(expert, in_proj, out_proj, cache=cache, frame=frame, noise=noise, acfg=acfg)

    delta = (actions - golden).abs().amax(dim=(0, 1))
    golden_xyz, _ = action_to_traj(golden, inputs.ego_history_xyz, inputs.ego_history_rot, acfg)
    xyz, _ = action_to_traj(actions, inputs.ego_history_xyz, inputs.ego_history_rot, acfg)
    position_error = torch.linalg.vector_norm(xyz - golden_xyz, dim=-1)
    logger.info(
        f"{cfg.expert.layers} layers, prefix {prefix_len}, {acfg.steps} steps: actions PCC "
        f"{pcc(golden, actions) * 100:.4f} %, max |delta| accel {delta[0]:.4f}, curvature {delta[1]:.4f} "
        f"(normalized); xyz max error {position_error.max():.4f} m at waypoint {int(position_error.argmax(-1)[0])}, "
        f"final-waypoint error {position_error[..., -1].max():.4f} m"
    )
    assert actions.dtype == torch.float32
    assert actions.shape == golden.shape
    assert_quality(golden, actions, pcc=PCC, ccc=PCC)
