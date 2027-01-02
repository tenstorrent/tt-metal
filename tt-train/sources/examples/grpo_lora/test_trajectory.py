# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for the batch layout. No device."""

import numpy as np
import pytest

from grpo_lora.trajectory import (
    GROUP,
    LENGTH_PENALTY,
    MAX_NEW,
    VOCAB,
    Group,
    centered_advantage,
    pack,
    shaped_advantage,
    trained_windows,
)


def answers(lengths, start=7):
    return [list(range(start + i, start + i + n)) for i, n in enumerate(lengths)]


def logprobs(lengths, rng):
    return [-rng.random(n).astype(np.float32) for n in lengths]


def group(lengths, rewards, prompt=(1, 2, 3), **kwargs):
    rng = np.random.default_rng(0)
    return pack(list(prompt), answers(lengths), logprobs(lengths, rng), rewards, **kwargs)


def test_pack_puts_each_answer_after_the_prompt():
    prompt, lengths = [11, 12, 13, 14], [5, 9, 1, 3]
    rng = np.random.default_rng(1)
    completions, old = answers(lengths), logprobs(lengths, rng)
    batch = pack(prompt, completions, old, [1, 0, 1, 0])
    assert batch.ids.shape == (GROUP, 128) and batch.ids.dtype == np.uint32
    for i, answer in enumerate(completions):
        start = len(prompt) - 1
        end = start + len(answer)
        # The model reads one token and predicts the next, so the inputs are the sequence without its last token.
        assert list(batch.ids[i, :end]) == prompt + answer[:-1]
        assert list(batch.targets[i, start:end]) == answer
        assert batch.mask[i].sum() == len(answer) and batch.mask[i, start:end].all()
        assert not batch.mask[i, :start].any() and not batch.mask[i, end:].any()
        assert np.array_equal(batch.old[i, start:end], old[i])
        assert not batch.old[i, end:].any() and not batch.targets[i, end:].any()


def test_pack_pads_to_a_chunk_or_a_bucket():
    assert group([200, 1, 1, 1], [1, 0, 0, 0]).ids.shape == (GROUP, 256)
    assert group([200, 1, 1, 1], [1, 0, 0, 0], chunk=64).ids.shape == (GROUP, 256)
    assert group([200, 1, 1, 1], [1, 0, 0, 0], buckets=(768, 2048)).ids.shape == (GROUP, 768)


def test_pack_trains_on_the_shaped_advantage():
    rewards, lengths = [1, 0, 1, 0], [5, 9, 1, 3]
    batch = group(lengths, rewards)
    assert np.allclose(batch.advantage, shaped_advantage(rewards, lengths))
    # Its weight is the advantage on every trained token of the answer, and nothing elsewhere.
    assert np.allclose(batch.weights, batch.mask * batch.advantage[:, None])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(prompt=()),  # no prompt
        dict(rewards=[1, 0, 1, 2]),  # a reward that is not a terminal 0 or 1
        dict(rewards=[1, 0, 1]),  # not four trajectories
        dict(lengths=[5, 0, 1, 3]),  # an empty answer
        dict(lengths=[5, MAX_NEW + 1, 1, 3]),  # an answer past the generation limit
        dict(chunk=48),  # a chunk that is not a whole number of tiles
    ],
)
def test_pack_rejects(kwargs):
    call = dict(lengths=[5, 9, 1, 3], rewards=[1, 0, 1, 0])
    call.update(kwargs)
    lengths, rewards = call.pop("lengths"), call.pop("rewards")
    with pytest.raises(ValueError):
        group(lengths, rewards, **call)


def test_pack_rejects_tokens_and_log_probabilities_it_cannot_train_on():
    with pytest.raises(ValueError):
        pack([1, 2], [[VOCAB]] * GROUP, [np.array([-0.5], np.float32)] * GROUP, [1, 0, 1, 0])
    with pytest.raises(ValueError):
        pack([1, 2], [[5]] * GROUP, [np.array([0.5], np.float32)] * GROUP, [1, 0, 1, 0])
    with pytest.raises(ValueError):
        pack([1, 2], [[5, 6]] * GROUP, [np.array([-0.5], np.float32)] * GROUP, [1, 0, 1, 0])


def test_a_group_that_scored_the_same_everywhere_does_not_train():
    for rewards in ([0, 0, 0, 0], [1, 1, 1, 1]):
        assert not shaped_advantage(rewards, [5, 9, 1, 3]).any()
        assert not group([5, 9, 1, 3], rewards).advantage.any()


def test_shaped_advantage_is_the_reference_linear_penalty():
    """prime-rl's grpo.py: the pass rate times the penalty weight times the answer's share of the longest answer."""
    rng = np.random.default_rng(2)
    for _ in range(200):
        lengths = rng.integers(1, 60, GROUP)
        rewards = rng.integers(0, 2, GROUP).astype(float)
        if rewards.min() == rewards.max():
            continue
        pass_rate = rewards.mean()
        reference = rewards - pass_rate * LENGTH_PENALTY * lengths / lengths.max()
        reference = reference - reference.mean()
        assert np.allclose(shaped_advantage(rewards, lengths), reference, atol=1e-12)
        assert abs(shaped_advantage(rewards, lengths).sum()) < 1e-12


def test_centered_advantage_is_the_group_relative_one():
    rewards = [1, 0, 1, 0]
    assert np.allclose(centered_advantage(rewards), (np.array(rewards) - 0.5) / (0.5 + 1e-4))


def test_weights_are_zero_off_the_answer():
    batch = Group(
        ids=np.zeros((GROUP, 8), np.uint32),
        targets=np.zeros((GROUP, 8), np.uint32),
        old=np.zeros((GROUP, 8), np.float32),
        mask=np.tile([1, 1, 0, 0, 0, 0, 0, 0], (GROUP, 1)).astype(np.float32),
        advantage=np.array([0.5, -0.5, 1.0, -1.0]),
    )
    assert np.array_equal(batch.weights[:, 2:], np.zeros((GROUP, 6)))
    assert np.array_equal(batch.weights[:, 0], batch.advantage)


def test_a_window_no_trajectory_trains_in_is_skipped():
    """The head's work per window is the same whether one token trains in it or every one does."""
    batch = group([5, 9, 1, 3], [1, 0, 1, 0], prompt=tuple(range(1, 300)), chunk=128)
    assert batch.ids.shape == (GROUP, 384)
    # The prompt is shared, so the two windows that end before its last token train nothing.
    assert list(trained_windows(batch.mask, 128)) == [False, False, True]
    assert list(trained_windows(batch.mask, 64)) == [False] * 4 + [True, False]


def test_the_windows_that_are_kept_hold_every_trained_token():
    rng = np.random.default_rng(5)
    for _ in range(50):
        lengths = rng.integers(1, 400, GROUP).tolist()
        prompt = list(range(1, int(rng.integers(1, 600))))
        batch = pack(prompt, answers(lengths), logprobs(lengths, rng), [1, 0, 1, 0], buckets=(1024, 2048))
        for chunk in (32, 128, 512):
            kept = trained_windows(batch.mask, chunk)
            assert kept.any()
            dropped = batch.mask.reshape(GROUP, -1, chunk)[:, ~kept]
            assert not dropped.any() and kept.sum() * chunk >= batch.mask.sum() / GROUP


def test_a_window_count_that_does_not_divide_the_width_is_refused():
    batch = group([5, 9, 1, 3], [1, 0, 1, 0])
    with pytest.raises(ValueError):
        trained_windows(batch.mask, 48)
