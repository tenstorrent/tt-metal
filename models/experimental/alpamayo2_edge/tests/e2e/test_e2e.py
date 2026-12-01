# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""End-to-end TT pipeline against the official model's capture on one Blackhole P100.

The teacher-forced tests force the same CoT and flow noise through both sides, so the trajectories differ only by
the device numerics of the vision tower, LM, expert and action projections.
"""

import os

import pytest
import torch
from loguru import logger
from tokenizers import Tokenizer

import ttnn
from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS, TEMPERATURE
from models.experimental.alpamayo2_edge.tests._util import PCC, full_depth_only, pcc
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tests.conftest import P100_MESH
from models.experimental.alpamayo2_edge.tests.forced_cot import driving_text_cot
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation import cases
from models.tt_dit.utils.check import assert_quality

SEED = cases.SEED
# Max Euclidean waypoint error against the official model with the same CoT and noise: about twice the worst measured
# error (6.4 cm, at the last waypoint), rounded. Its fit on real driving data is checked in #66402.
POSITION_BOUND_M = 0.13
LM_HEAD_DTYPES = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}


def _assert_finite(**tensors: torch.Tensor) -> None:
    for name, value in tensors.items():
        assert bool(torch.isfinite(value).all()), f"{name} has NaN or Inf"


def _position_error(golden_xyz: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
    """Euclidean error in meters per waypoint, [..., N]."""
    return torch.linalg.vector_norm(xyz - golden_xyz, dim=-1)


@pytest.fixture(scope="module")
def golden(official) -> dict:
    """The official outputs for the forced CoT on two samples, and the flow noise both sides start from."""
    return {
        "vision": official["vision"],
        "prefill_logits": official["logits"][:1],
        "cot_tokens": official["tokens"],
        "offsets": official["offsets"],
        "cot_logits": official["logits"][None],
        "noise": official["flow_x"][0],
        "actions": official["actions"],
        "xyz": official["xyz"],
        "rot": official["rot"],
    }


def _decode_quality(golden_logits: torch.Tensor, logits: torch.Tensor) -> dict:
    """Agreement of the per-step [1, T, V] logits with the official ones, at the sampling temperature."""
    golden_logits, logits = golden_logits[0].double(), logits[0].double()
    golden_ids, ids = golden_logits.argmax(-1), logits.argmax(-1)
    disagree = (golden_ids != ids).nonzero().flatten().tolist()
    top2 = golden_logits.topk(2, dim=-1).values
    log_p = torch.log_softmax(golden_logits / TEMPERATURE, dim=-1)
    log_q = torch.log_softmax(logits / TEMPERATURE, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1)
    return {
        "agreement": 1 - len(disagree) / golden_logits.shape[0],
        # Per disagreeing step: the official top-1 minus top-2 logit, and how far the TT logit of the official
        # choice falls below the TT argmax.
        "disagreements": [
            (
                t,
                float(top2[t, 0] - top2[t, 1]),
                float(logits[t, ids[t]] - logits[t, golden_ids[t]]),
            )
            for t in disagree
        ],
        "kl_mean": float(kl.mean()),
        "kl_max": float(kl.max()),
    }


def _log_decode_quality(label: str, quality: dict) -> None:
    logger.info(
        f"{label}: argmax agreement {quality['agreement'] * 100:.1f} %, "
        f"KL(official, tt) at T={TEMPERATURE} mean {quality['kl_mean']:.3e} max {quality['kl_max']:.3e} nats"
    )
    for step, ref_margin, tt_margin in quality["disagreements"]:
        logger.info(
            f"{label}: step {step:3d} disagrees: official top-1 - top-2 margin {ref_margin:.4f}, "
            f"TT argmax - TT logit of the official choice {tt_margin:.4f}"
        )


@P100_MESH
@pytest.mark.timeout(1500)
def test_e2e_teacher_forced(mesh_device, cfg, sample_inputs, golden):
    inputs = sample_inputs
    forced = driving_text_cot(cfg)
    noise = golden["noise"][:1]
    seq, steps, n = inputs.input_ids.shape[1], forced.shape[0], cfg.action.n_waypoints

    model = Alpamayo2EdgeTT.from_pretrained(mesh_device, cfg)
    run = model.run(inputs, forced_cot=forced, noise=noise, keep_intermediates=True)
    pred = run.prediction

    _assert_finite(vision=run.vision_embeds, logits=run.cot.logits, actions=pred.actions, xyz=pred.xyz, rot=pred.rot)
    assert torch.equal(pred.cot_tokens, forced[None])
    assert run.cot.offsets.tolist() == golden["offsets"][:1].tolist() == [seq + steps]
    assert pred.xyz.shape == (1, n, 3)
    assert pred.rot.shape == (1, n, 3, 3)
    assert pred.actions.shape == (1, n, cfg.action.action_dim)

    step_pccs = torch.tensor([pcc(golden["cot_logits"][:, t], run.cot.logits[:, t]) for t in range(steps)])
    error = _position_error(golden["xyz"][:1], pred.xyz)[0]
    logger.info(
        f"S={seq}, {steps} forced CoT tokens, layers vision/LM/expert "
        f"{cfg.vision.layers}/{cfg.text.layers}/{cfg.expert.layers}; timings "
        + ", ".join(f"{k} {v:.1f} s" for k, v in run.timings.items())
    )
    logger.info(f"vision embeds PCC {pcc(golden['vision'], run.vision_embeds) * 100:.4f} %")
    logger.info(f"prefill last logits PCC {pcc(golden['prefill_logits'], run.cot.logits[:, 0]) * 100:.4f} %")
    logger.info(
        f"decode logits PCC min {step_pccs.min() * 100:.4f} % (step {int(step_pccs.argmin())}), "
        f"mean {step_pccs.mean() * 100:.4f} %"
    )
    logger.info(f"actions PCC {pcc(golden['actions'][:1], pred.actions) * 100:.4f} %")
    logger.info(
        f"xyz PCC {pcc(golden['xyz'][:1], pred.xyz) * 100:.6f} %, max position error {error.max():.4f} m "
        f"at waypoint {int(error.argmax())}, final waypoint {error[-1]:.4f} m"
    )
    _log_decode_quality("bf8 lm_head", _decode_quality(golden["cot_logits"], run.cot.logits))

    assert_quality(golden["vision"], run.vision_embeds, pcc=PCC)
    assert_quality(golden["prefill_logits"], run.cot.logits[:, 0], pcc=PCC)
    # Written so that a NaN PCC fails too.
    failing = (~(step_pccs >= PCC)).nonzero().flatten().tolist()
    assert not failing, f"decode steps {failing} have logits PCC below {PCC}: {step_pccs[failing].tolist()}"
    assert_quality(golden["actions"][:1], pred.actions, pcc=PCC, ccc=PCC)
    # Forward motion dominates the xyz PCC, so the trajectory gate is the position error.
    assert error.max() < POSITION_BOUND_M, f"max position error {error.max():.4f} m >= {POSITION_BOUND_M} m"


@P100_MESH
@pytest.mark.timeout(1500)
@pytest.mark.skipif(os.environ.get("ALPAMAYO_MEASURE") != "1", reason="a measurement; set ALPAMAYO_MEASURE=1 to run")
@pytest.mark.parametrize("lm_head", list(LM_HEAD_DTYPES))
def test_e2e_lm_head_decode_quality(mesh_device, cfg, sample_inputs, golden, lm_head):
    """A measurement, not a gate: teacher-forced decode agreement and CoT time with the lm_head in bf8 or bf16.

    The second run is timed, so the kernels are compiled and cached.
    """
    inputs = sample_inputs
    forced = driving_text_cot(cfg)
    noise = golden["noise"][:1]

    model = Alpamayo2EdgeTT.from_pretrained(mesh_device, cfg, lm_head_dtype=LM_HEAD_DTYPES[lm_head])
    model.run(inputs, forced_cot=forced, noise=noise, keep_intermediates=True)
    run = model.run(inputs, forced_cot=forced, noise=noise, keep_intermediates=True)

    _assert_finite(logits=run.cot.logits, xyz=run.prediction.xyz)
    assert torch.equal(run.prediction.cot_tokens, forced[None])
    step_pccs = torch.tensor([pcc(golden["cot_logits"][:, t], run.cot.logits[:, t]) for t in range(forced.shape[0])])
    logger.info(
        f"{lm_head} lm_head: warm timings "
        + ", ".join(f"{k} {v:.2f} s" for k, v in run.timings.items())
        + f"; decode logits PCC min {step_pccs.min() * 100:.4f} %, mean {step_pccs.mean() * 100:.4f} %"
    )
    _log_decode_quality(f"{lm_head} lm_head", _decode_quality(golden["cot_logits"], run.cot.logits))


@P100_MESH
@pytest.mark.timeout(1500)
@full_depth_only
def test_e2e_free_running_smoke(mesh_device, cfg, sample_inputs):
    """Seeded sampling to the anchor gives a trajectory and the CoT the official model samples with the same seed.

    Running out of tokens without an anchor is the other possible outcome of `infer`; it fails this test.
    """
    inputs = sample_inputs
    anchor = cfg.tokens.future_start
    official_cot = load(cases.SAMPLED, "checkpoint")["tokens"][0].tolist()
    model = Alpamayo2EdgeTT.from_pretrained(mesh_device, cfg)

    try:
        pred = model.infer(inputs, seed=SEED)
    except ValueError as error:
        pytest.fail(
            f"expected a trajectory with the CoT {official_cot}, got no anchor in {MAX_NEW_TOKENS} tokens: {error}"
        )

    tokenizer = Tokenizer.from_file(str(cfg.model_dir / "tokenizer.json"))
    text = tokenizer.decode(pred.cot_tokens[0].tolist(), skip_special_tokens=False)
    logger.info(f"outcome: trajectory; sampled CoT ({pred.cot_tokens.shape[1]} tokens): {text!r}")
    logger.info(f"xyz waypoints 0, 31, 63: {pred.xyz[0, [0, 31, 63]].tolist()}")
    assert pred.xyz.shape == (1, cfg.action.n_waypoints, 3)
    assert pred.cot_tokens[0].tolist() == official_cot
    assert int(pred.cot_tokens[0, -1]) == anchor
    _assert_finite(actions=pred.actions, xyz=pred.xyz, rot=pred.rot)


@P100_MESH
@pytest.mark.timeout(1500)
def test_e2e_two_samples_smoke(mesh_device, cfg, sample_inputs, golden):
    """Two samples of one prompt: the repeated cache, two-row decode and two-row expert, one noise row each."""
    inputs = sample_inputs
    forced = driving_text_cot(cfg)
    noise = golden["noise"]
    n = cfg.action.n_waypoints

    model = Alpamayo2EdgeTT.from_pretrained(mesh_device, cfg)
    pred = model.infer(inputs, num_samples=2, forced_cot=forced, noise=noise)

    assert pred.xyz.shape == (2, n, 3)
    assert pred.rot.shape == (2, n, 3, 3)
    assert torch.equal(pred.cot_tokens, forced.expand(2, -1))
    _assert_finite(actions=pred.actions, xyz=pred.xyz, rot=pred.rot)
    for row in range(2):
        own = _position_error(golden["xyz"][row], pred.xyz[row]).max()
        other = _position_error(golden["xyz"][1 - row], pred.xyz[row]).max()
        logger.info(
            f"sample {row}: xyz PCC {pcc(golden['xyz'][row], pred.xyz[row]) * 100:.6f} %, "
            f"max position error {own:.4f} m (vs the other sample's official {other:.4f} m)"
        )
        # Forward motion dominates the xyz PCC, so it barely separates the two noise draws; the error does.
        assert own < other, f"sample {row} is closer to the other sample's official trajectory"
        assert own < POSITION_BOUND_M, f"sample {row}: max position error {own:.4f} m >= {POSITION_BOUND_M} m"
