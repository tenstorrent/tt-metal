# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""End-to-end TT pipeline against the official model's capture on one Blackhole P100.

The teacher-forced tests force the same CoT and flow noise through both sides, so the trajectories differ only by
the device numerics of the vision tower, LM, expert and action projections.
"""

import pytest
import torch
from loguru import logger
from tokenizers import Tokenizer

import ttnn

from models.experimental.alpamayo2_edge.common.sampling import MAX_NEW_TOKENS, TEMPERATURE
from models.experimental.alpamayo2_edge.tests._util import full_depth_only, pcc
from models.experimental.alpamayo2_edge.validation.cases import PCC
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.validation.forced_cot import driving_text_cot
from models.experimental.alpamayo2_edge.tt.generate import PAST_ANCHOR
from models.experimental.alpamayo2_edge.tt.model import Alpamayo2EdgeTT
from models.experimental.alpamayo2_edge.validation import cases
from models.tt_dit.utils.check import assert_quality

# Max Euclidean waypoint error against the official model with the same CoT and noise: about twice the worst measured
# error (README), rounded up.
POSITION_BOUND_M = 0.12
# Row 0 of the two-anchor test anchors after this many of the driving text's 127 tokens, so its anchor sits more than
# a cache tile before row 1's, and it decodes the rest of the text past its anchor while row 1 reaches its own.
EARLY_ANCHOR_TEXT = 40
# Max Euclidean waypoint error of a row of the two-anchor run against its one-sample run: about three times the worst
# measured error (3.2 mm; the rows are not bit-identical to B = 1), rounded up. An expert mask that lets row 0 attend
# to its text past the anchor moves it 8.1 cm, while its actions PCC stays at 99.4 %: this bound is the gate.
ROWS_POSITION_BOUND_M = 0.01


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
        "offsets": official["offsets"],
        "cot_logits": official["logits"][None],
        "noise": official["flow_x"][0],
        "actions": official["actions"],
        "xyz": official["xyz"],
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


@pytest.mark.timeout(1500)
def test_e2e_teacher_forced(device, cfg, sample_inputs, golden):
    inputs = sample_inputs
    forced = driving_text_cot(cfg)
    noise = golden["noise"][:1]
    seq, steps, n = inputs.input_ids.shape[1], forced.shape[0], cfg.action.n_waypoints

    model = Alpamayo2EdgeTT.from_pretrained(device, cfg)
    run = model.run(inputs, forced_cot=forced, noise=noise, keep_intermediates=True)
    pred = run.prediction

    # The PCC and position gates reject NaN in everything else.
    _assert_finite(rot=pred.rot)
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
    logger.info(
        f"decode logits PCC min {step_pccs.min() * 100:.4f} % (step {int(step_pccs.argmin())}), "
        f"mean {step_pccs.mean() * 100:.4f} %"
    )
    logger.info(f"actions PCC {pcc(golden['actions'][:1], pred.actions) * 100:.4f} %")
    logger.info(
        f"xyz PCC {pcc(golden['xyz'][:1], pred.xyz) * 100:.6f} %, max position error {error.max():.4f} m "
        f"at waypoint {int(error.argmax())}, final waypoint {error[-1]:.4f} m"
    )
    _log_decode_quality(golden["cot_logits"], run.cot.logits)

    assert_quality(golden["vision"], run.vision_embeds, pcc=PCC)
    # Step 0 is the prefill's last logits. Written so that a NaN PCC fails too.
    failing = (~(step_pccs >= PCC)).nonzero().flatten().tolist()
    assert not failing, f"decode steps {failing} have logits PCC below {PCC}: {step_pccs[failing].tolist()}"
    assert_quality(golden["actions"][:1], pred.actions, pcc=PCC, ccc=PCC)
    # Forward motion dominates the xyz PCC, so the trajectory gate is the position error.
    assert error.max() < POSITION_BOUND_M, f"max position error {error.max():.4f} m >= {POSITION_BOUND_M} m"

    # A second call allocates a fresh cache and reuses the compiled programs; it must give the same result.
    again = model.infer(inputs, forced_cot=forced, noise=noise)
    assert torch.equal(again.actions, pred.actions)
    assert torch.equal(again.xyz, pred.xyz)


@pytest.mark.timeout(1500)
@full_depth_only
def test_e2e_free_running_smoke(device, cfg, sample_inputs):
    """Seeded sampling to the anchor gives a trajectory and the CoT the official model samples with the same seed.

    Running out of tokens without an anchor is the other possible outcome of `infer`; it fails this test.
    """
    inputs = sample_inputs
    official_cot = load(cases.SAMPLED, "checkpoint")["tokens"][0].tolist()
    model = Alpamayo2EdgeTT.from_pretrained(device, cfg)

    try:
        pred = model.infer(inputs, seed=cases.SEED)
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
    _assert_finite(actions=pred.actions, xyz=pred.xyz, rot=pred.rot)


@pytest.mark.timeout(1500)
def test_e2e_two_samples_smoke(device, cfg, sample_inputs, golden):
    """Two samples of one prompt: the repeated cache, two-row decode and two-row expert, one noise row each."""
    inputs = sample_inputs
    forced = driving_text_cot(cfg)
    noise = golden["noise"]
    n = cfg.action.n_waypoints

    model = Alpamayo2EdgeTT.from_pretrained(device, cfg)
    pred = model.infer(inputs, num_samples=2, forced_cot=forced, noise=noise)

    assert pred.xyz.shape == (2, n, 3)
    assert pred.rot.shape == (2, n, 3, 3)
    assert torch.equal(pred.cot_tokens, forced.expand(2, -1))
    # The position gates below reject NaN in the actions and xyz.
    _assert_finite(rot=pred.rot)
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


@pytest.mark.timeout(1500)
def test_e2e_rows_with_different_anchors(device, cfg, sample_inputs):
    """Two samples whose anchors fall in different tiles of the cache: each row matches a one-sample run of its own
    CoT and noise.

    Row 0 decodes past its anchor until row 1 has one, so the expert's per-row mask and RoPE positions, its masking of
    row 0's text after the anchor, and the per-row action rows all differ between the two rows.
    """
    inputs = sample_inputs
    seq, n = inputs.input_ids.shape[1], cfg.action.n_waypoints
    full = driving_text_cot(cfg)
    early = torch.cat([full[:EARLY_ANCHOR_TEXT], full[-1:]])
    # Row 0's filler after its anchor is the rest of the driving text, which holds no anchor.
    forced = torch.stack([torch.cat([early, full[EARLY_ANCHOR_TEXT:-1]]), full])
    cots = (early, full)
    noise = torch.randn(2, n, cfg.action.action_dim, generator=torch.Generator().manual_seed(cases.SEED))

    model = Alpamayo2EdgeTT.from_pretrained(device, cfg)
    run = model.run(inputs, num_samples=2, forced_cot=forced, noise=noise)
    pred = run.prediction

    offsets = run.cot.offsets.tolist()
    assert offsets == [seq + len(early), seq + len(full)]
    assert offsets[0] // ttnn.TILE_SIZE != offsets[1] // ttnn.TILE_SIZE
    assert pred.cot_tokens[0].tolist() == early.tolist() + [PAST_ANCHOR] * (len(full) - len(early))
    assert torch.equal(pred.cot_tokens[1], full)
    _assert_finite(rot=pred.rot)

    for row, cot in enumerate(cots):
        single = model.infer(inputs, forced_cot=cot, noise=noise[row : row + 1])
        assert torch.equal(single.cot_tokens[0], cot)
        error = _position_error(single.xyz[0], pred.xyz[row])
        logger.info(
            f"row {row} (offset {offsets[row]}) vs its one-sample run: "
            f"bit-identical actions {torch.equal(single.actions[0], pred.actions[row])}, "
            f"actions PCC {pcc(single.actions[0], pred.actions[row]) * 100:.6f} %, "
            f"max position error {error.max():.6f} m at waypoint {int(error.argmax())}"
        )
        assert_quality(single.actions[0], pred.actions[row], pcc=PCC, ccc=PCC)
        assert (
            error.max() < ROWS_POSITION_BOUND_M
        ), f"row {row}: max position error {error.max():.4f} m >= {ROWS_POSITION_BOUND_M} m"
