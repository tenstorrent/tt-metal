# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TT action expert and its flow against the official model's capture on one Blackhole P100.

The expert attends over the official model's teacher-forced prefix cache, loaded into the TT cache as is, so the TT
LM plays no part and both sides see the same prefix rows. They read sample 0 of the official run.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.alpamayo2_edge.common.action import action_to_traj, flow_times
from models.experimental.alpamayo2_edge.common.weights import load_weights
from models.experimental.alpamayo2_edge.tests._util import (
    EXPERT_PRECISION,
    PRECISION,
    checkpoint_only,
    gate,
    pcc,
    traced_model,
)
from models.experimental.alpamayo2_edge.tt.expert.action_in_proj import TtActionInProj
from models.experimental.alpamayo2_edge.tt.expert.inputs import MASKED_SCORE, TtExpertInputs, expert_cache_start
from models.experimental.alpamayo2_edge.tt.expert.model import TtActionExpert
from models.experimental.alpamayo2_edge.tt.expert.model_config import ACTION_DTYPE
from models.experimental.alpamayo2_edge.tt.expert.traced_flow import TtTracedFlow
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN
from models.experimental.alpamayo2_edge.tt.text.rope import TtDecodeRope, mrope_pair_tables, to_pair_order
from models.experimental.alpamayo2_edge.tt.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.tt_dit.utils.check import assert_quality

# Fills the cache rows between the prefix and the action rows: any attention weight that leaks onto them breaks the
# PCC.
POISON = 1000.0
# Lowered on purpose below the standard cases.PCC when the expert runs below FULL_PRECISION. At the default
# precision, single velocity steps on random weights drop to a PCC of about 0.94 and a CCC of about 0.87, and the
# 10-step flow's CCC to about 0.979. The checkpoint's single velocity steps on a one-layer expert drop to a PCC of
# about 0.986 and a CCC of about 0.978. The flow's PCC keeps the standard gate.
RANDOM_VELOCITY_PCC = gate(PCC, 0.80, EXPERT_PRECISION)
RANDOM_VELOCITY_CCC = gate(PCC, 0.60, EXPERT_PRECISION)
VELOCITY_PCC = gate(PCC, 0.98, EXPERT_PRECISION)
VELOCITY_CCC = gate(PCC, 0.95, EXPERT_PRECISION)
FLOW_CCC = gate(PCC, 0.97, EXPERT_PRECISION)


@pytest.fixture
def prefix_caches(device, cfg, official) -> tuple[list[TtLayerKVCache], int]:
    """The official prefix of sample 0 in the TT caches, the rows up to the action rows poisoned, and its length."""
    prefix_len = int(official["offsets"][0])
    start = expert_cache_start(MAX_CACHE_LEN, cfg.action.n_waypoints)
    caches = []
    for layer in range(cfg.text.layers):
        cache = TtLayerKVCache(device, cfg.text, MAX_CACHE_LEN, PRECISION.kv_cache)
        for name, buffer in (("k", cache.keys), ("v", cache.values)):
            rows = torch.zeros(tuple(buffer.shape))
            official_rows = official[name][layer][:1, :, :prefix_len]
            rows[:, :, :prefix_len] = to_pair_order(official_rows, cfg.text.head_dim) if name == "k" else official_rows
            rows[:, :, prefix_len:start] = POISON
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(rows, dtype=buffer.dtype, layout=ttnn.TILE_LAYOUT), buffer)
        caches.append(cache)
    return caches, prefix_len


def _expert_inputs(device, cfg) -> TtExpertInputs:
    """As the model builds them, over the language model's rotary table."""
    rope = TtDecodeRope(device, cfg.text, MAX_CACHE_LEN)
    return TtExpertInputs(device, rope, MAX_CACHE_LEN, cfg.action.n_waypoints, cfg.expert.heads // cfg.expert.kv_heads)


# Weight-independent.
@checkpoint_only
def test_expert_inputs(device, cfg, sample_inputs, official):
    """`advance`, as each decode step calls it, moves the positions on device to the official prefix. The expert's
    mask built from them shows the action tokens what the official mask over the prefix and the action tokens does,
    and nothing between, and its rotary tables are those of the official action positions."""
    prefix_len, n = int(official["offsets"][0]), cfg.action.n_waypoints
    rope_delta = int(sample_inputs.rope_deltas.reshape(-1)[0])
    steps = 5
    positions = TtDecodePositions(device, n)
    positions.write(prefix_len - steps, rope_delta)
    for _ in range(steps):
        positions.advance()
    assert int(ttnn.to_torch(positions.cache_index).reshape(-1)[0]) == prefix_len
    assert (ttnn.to_torch(positions.rope_position) == prefix_len + rope_delta).all()

    cos, sin, mask = (ttnn.to_torch(t)[0, 0].float() for t in _expert_inputs(device, cfg)(positions))
    # One block of rows per query head sharing a KV head, all alike.
    assert torch.equal(mask, mask[:n].repeat(cfg.expert.heads // cfg.expert.kv_heads, 1))
    official_visible = official["expert_attention_mask"][0, 0] == 0
    visible = mask[:n] == 0
    assert torch.equal(visible[:, :prefix_len], official_visible[:, :prefix_len])
    assert torch.equal(visible[:, -n:], official_visible[:, prefix_len:])
    assert not visible[:, prefix_len:-n].any()
    assert (mask[:n][~visible] == MASKED_SCORE).all()
    golden_cos, golden_sin = mrope_pair_tables(cfg.expert, official["expert_position_ids"][:, 0])
    # Both sides are bf16 rows of the same fp32 tables.
    torch.testing.assert_close(cos, golden_cos.bfloat16().float(), rtol=0, atol=0)
    torch.testing.assert_close(sin, golden_sin.bfloat16().float(), rtol=0, atol=0)


def test_in_proj(device, cfg, blocks):
    """The action in-projection at one flow step, on its own: the velocity test sees it only through the expert."""
    captured = blocks["in_proj"]
    assert captured["t"][0].item() == flow_times(cfg.action.steps)[cases.IN_PROJ_STEP].item()
    in_proj = TtActionInProj(device, cfg.action, load_weights(cfg.model_dir, "expert.action_in_proj."))
    x = ttnn.from_torch(captured["x"][:1, None], dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.to_torch(in_proj(x, cases.IN_PROJ_STEP))[:, 0].float()
    golden = captured["out"][:1]
    logger.info(f"in_proj at step {cases.IN_PROJ_STEP}: PCC {pcc(golden, out) * 100:.4f} %")
    assert out.shape == golden.shape
    assert_quality(golden, out, pcc=PCC)


@pytest.mark.timeout(1500)
def test_velocity_every_step(device, cfg, weights, sample_inputs, official, prefix_caches):
    """The TT velocity at each official Euler step's input, so a step's error cannot carry into the next."""
    caches, prefix_len = prefix_caches
    n = cfg.action.n_waypoints
    assert torch.equal(torch.stack([t.reshape(-1)[0] for t in official["flow_t"]]), flow_times(cfg.action.steps)[:-1])
    expert = TtActionExpert.from_checkpoint(device, cfg, PRECISION)
    positions = TtDecodePositions(device, n)
    positions.write(prefix_len, int(sample_inputs.rope_deltas.reshape(-1)[0]))
    cos, sin, mask = _expert_inputs(device, cfg)(positions)

    velocities = []
    for step, x in enumerate(official["flow_x"]):
        tt_x = ttnn.from_torch(x[:1, None], dtype=ACTION_DTYPE, layout=ttnn.TILE_LAYOUT, device=device)
        v = ttnn.to_torch(expert.velocity(tt_x, step, cos, sin, mask, caches))[:, 0].float()
        logger.info(
            f"{prefix_len}-row prefix, step {step}: velocity PCC {pcc(official['flow_v'][step][:1], v) * 100:.4f} %"
        )
        velocities.append(v)
    # Every step is measured and logged before the first failing one stops the test.
    pcc_gate, ccc_gate = (
        (VELOCITY_PCC, VELOCITY_CCC) if weights == "checkpoint" else (RANDOM_VELOCITY_PCC, RANDOM_VELOCITY_CCC)
    )
    for golden, v in zip(official["flow_v"], velocities):
        assert v.shape == golden[:1].shape
        assert_quality(golden[:1], v, pcc=pcc_gate, ccc=ccc_gate)


# The 10-step flow is chaotic on random weights.
@checkpoint_only
@traced_model
@pytest.mark.timeout(1500)
def test_flow(device, cfg, sample_inputs, official, prefix_caches):
    """The whole flow, run op by op, captured, then replayed: each gives the official actions."""
    inputs, acfg = sample_inputs, cfg.action
    caches, prefix_len = prefix_caches
    noise, golden = official["flow_x"][0][0], official["actions"][:1]
    positions = TtDecodePositions(device, acfg.n_waypoints)
    positions.write(prefix_len, int(inputs.rope_deltas.reshape(-1)[0]))
    expert = TtActionExpert.from_checkpoint(device, cfg, PRECISION)
    flow = TtTracedFlow(device, expert, acfg, caches, positions, _expert_inputs(device, cfg))
    flow.set_noise(noise)
    try:
        runs = [flow()[None] for _ in range(3)]
    finally:
        flow.release()
    actions = runs[0]
    golden_xyz, _ = action_to_traj(golden, inputs.ego_history_xyz, inputs.ego_history_rot, acfg)
    xyz, _ = action_to_traj(actions, inputs.ego_history_xyz, inputs.ego_history_rot, acfg)
    position_error = torch.linalg.vector_norm(xyz - golden_xyz, dim=-1)
    logger.info(
        f"{cfg.expert.layers} layers, prefix {prefix_len}, {acfg.steps} steps: actions PCC "
        f"{pcc(golden, actions) * 100:.4f} %; xyz max error {position_error.max():.4f} m"
    )
    assert actions.shape == golden.shape
    assert all(torch.equal(run, actions) for run in runs[1:]), "the trace's replays differ from the op-by-op run"
    assert_quality(golden, actions, pcc=PCC, ccc=FLOW_CCC)
