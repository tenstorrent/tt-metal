# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""End-to-end TT pipeline against the official model's capture on one Blackhole P100.

The teacher-forced test forces the same CoT and flow noise through both sides, so the trajectories differ only by
the device numerics of the vision tower, LM, expert and action projections.
"""

import pytest
import torch
from loguru import logger
from tokenizers import Tokenizer

from models.experimental.alpamayo2_edge.common.sampling import TEMPERATURE
from models.experimental.alpamayo2_edge.tests._util import (
    LOGITS_PCC,
    PRECISION,
    full_depth_only,
    gate,
    pcc,
    traced_model,
)
from models.experimental.alpamayo2_edge.validation.forced_cot import driving_text_cot
from models.experimental.alpamayo2_edge.tt.model import COT_CAP, Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation import cases
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.tt_dit.utils.check import assert_quality

# Lowered on purpose below the standard cases.PCC when any block runs below FULL_PRECISION: at the default
# precision the actions' PCC drops to about 0.99 and their CCC to about 0.93.
ACTIONS_PCC = gate(PCC, 0.98)
ACTIONS_CCC = gate(PCC, 0.90)
# Max Euclidean waypoint error against the official model with the same CoT and noise: about twice the worst
# measured at FULL_PRECISION (README), rounded up. Loosened on purpose below it, where the worst waypoint lands
# about 0.34 m off at the default precision.
POSITION_BOUND_M = gate(0.12, 0.5)


def _assert_finite(**tensors: torch.Tensor) -> None:
    for name, value in tensors.items():
        assert bool(torch.isfinite(value).all()), f"{name} has NaN or Inf"


def _position_error(golden_xyz: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    """Euclidean error in meters per waypoint, [..., N]."""
    return torch.linalg.vector_norm(xyz - golden_xyz, dim=-1)


@pytest.fixture(scope="module")
def golden(official) -> dict:
    """The official outputs of sample 0 for the forced CoT, and the flow noise both sides start from."""
    return {
        "cot_logits": official["logits"][None],
        "noise": official["flow_x"][0][:1],
        "actions": official["actions"][:1],
        "xyz": official["xyz"][:1],
    }


def _log_decode_quality(golden_logits: torch.Tensor, logits: torch.Tensor) -> None:
    """Logs the argmax agreement and KL of the per-step [1, T, V] logits against the official ones, at the sampling
    temperature, and for each disagreeing step how close the official top two are and how far TT is off."""
    golden_logits, logits = golden_logits[0].double(), logits[0].double()
    golden_ids, ids = golden_logits.argmax(-1), logits.argmax(-1)
    disagree = (golden_ids != ids).nonzero().flatten().tolist()
    log_p = torch.log_softmax(golden_logits / TEMPERATURE, dim=-1)
    log_q = torch.log_softmax(logits / TEMPERATURE, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1)
    logger.info(
        f"decode: argmax agreement {(1 - len(disagree) / golden_logits.shape[0]) * 100:.1f} %, "
        f"KL(official, tt) at T={TEMPERATURE} mean {kl.mean():.3e} max {kl.max():.3e} nats"
    )
    top2 = golden_logits.topk(2, dim=-1).values
    for t in disagree:
        logger.info(
            f"decode: step {t:3d} disagrees: official top-1 - top-2 margin {top2[t, 0] - top2[t, 1]:.4f}, "
            f"TT argmax - TT logit of the official choice {logits[t, ids[t]] - logits[t, golden_ids[t]]:.4f}"
        )


@full_depth_only
@traced_model
@pytest.mark.timeout(1500)
def test_e2e_teacher_forced(device, cfg, sample_inputs, golden):
    inputs = sample_inputs
    forced = driving_text_cot(cfg)
    noise = golden["noise"]
    seq, steps, n = inputs.input_ids.shape[1], forced.shape[0], cfg.action.n_waypoints

    # The capture's flow runs the config's steps.
    with Alpamayo2EdgeTT.from_pretrained(device, cfg, precision=PRECISION, flow_steps=cfg.action.steps) as model:
        run = model.run(inputs, forced_cot=forced, noise=noise, read_cot_logits=True)
        # The first call ran the prefill and the flow op by op; this one captures and replays their traces.
        again = model.infer(inputs, forced_cot=forced, noise=noise)
    pred = run.prediction

    # The PCC and position gates reject NaN in everything else.
    _assert_finite(rot=pred.rot)
    assert torch.equal(pred.cot_tokens, forced[None])
    assert pred.xyz.shape == (1, n, 3)
    assert pred.rot.shape == (1, n, 3, 3)
    assert pred.actions.shape == (1, n, cfg.action.action_dim)

    step_pccs = torch.tensor([pcc(golden["cot_logits"][:, t], run.cot_logits[:, t]) for t in range(steps)])
    error = _position_error(golden["xyz"], pred.xyz)[0]
    logger.info(
        f"S={seq}, {steps} forced CoT tokens, layers vision/LM/expert "
        f"{cfg.vision.layers}/{cfg.text.layers}/{cfg.expert.layers}; {run.seconds:.1f} s"
    )
    logger.info(
        f"decode logits PCC min {step_pccs.min() * 100:.4f} % (step {int(step_pccs.argmin())}), "
        f"mean {step_pccs.mean() * 100:.4f} %"
    )
    logger.info(f"actions PCC {pcc(golden['actions'], pred.actions) * 100:.4f} %")
    logger.info(
        f"xyz PCC {pcc(golden['xyz'], pred.xyz) * 100:.6f} %, max position error {error.max():.4f} m "
        f"at waypoint {int(error.argmax())}, final waypoint {error[-1]:.4f} m"
    )
    _log_decode_quality(golden["cot_logits"], run.cot_logits)

    # Step 0 is the prefill's last logits. Written so that a NaN PCC fails too.
    failing = (~(step_pccs >= LOGITS_PCC)).nonzero().flatten().tolist()
    assert not failing, f"decode steps {failing} have logits PCC below {LOGITS_PCC}: {step_pccs[failing].tolist()}"
    assert_quality(golden["actions"], pred.actions, pcc=ACTIONS_PCC, ccc=ACTIONS_CCC)
    # Forward motion dominates the xyz PCC, so the trajectory gate is the position error.
    assert error.max() < POSITION_BOUND_M, f"max position error {error.max():.4f} m >= {POSITION_BOUND_M} m"
    assert torch.equal(again.actions, pred.actions)
    assert torch.equal(again.xyz, pred.xyz)


@traced_model
@pytest.mark.timeout(1500)
def test_e2e_free_running_smoke(device, cfg, sample_inputs):
    """Seeded sampling on device gives a CoT that ends with the anchor within `COT_CAP` tokens, or, at the cap,
    the anchor the device draws in place of the next token, and a finite trajectory. With a cap of one token,
    the same seed gives its first draw and then the anchor, or the anchor alone if it is that draw.

    The device draws from its own generator, so the CoT is not the one the official model samples with the same seed.
    """
    with Alpamayo2EdgeTT.from_pretrained(device, cfg, precision=PRECISION) as model:
        pred = model.infer(sample_inputs, seed=cases.SEED)
        cut = model.infer(sample_inputs, seed=cases.SEED, max_new_tokens=1)

    tokens = pred.cot_tokens[0].tolist()
    tokenizer = Tokenizer.from_file(str(cfg.model_dir / "tokenizer.json"))
    logger.info(
        f"sampled CoT ({len(tokens)} tokens): {tokenizer.decode(tokens, skip_special_tokens=False)!r}; "
        f"xyz waypoints 0, 31, 63: {pred.xyz[0, [0, 31, 63]].tolist()}"
    )
    anchor = cfg.tokens.future_start
    assert tokens[-1] == anchor and anchor not in tokens[:-1]
    assert len(tokens) <= COT_CAP + 1
    # Cut after one draw: the anchor is decoded in place of the second.
    assert cut.cot_tokens[0].tolist() == ([anchor] if tokens[0] == anchor else [tokens[0], anchor])
    assert pred.xyz.shape == (1, cfg.action.n_waypoints, 3)
    _assert_finite(actions=pred.actions, xyz=pred.xyz, rot=pred.rot)
