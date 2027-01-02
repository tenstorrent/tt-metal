# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""One prompt, four independently sampled completions, teacher-forced at the saved policy temperature."""

from dataclasses import dataclass

import numpy as np

MAX_NEW = 8192
MAX_PROMPT = 1024
VOCAB = 128256
GROUP = 4
TEMPERATURE = 1.0  # verl and prime-rl default
LENGTH_PENALTY = 0.1  # prime-rl 'linear' penalty on output tokens, weight from its IPO ablation


@dataclass
class Group:
    """The four trajectories of one prompt, padded to a common width.

    ``ids`` and ``targets`` are ``uint32`` ``[GROUP, width]``, ``old`` (the behaviour log probabilities) and
    ``mask`` (1.0 on a trained position) are ``float32`` of the same shape, and ``advantage`` is one ``float64``
    per trajectory.
    """

    ids: np.ndarray
    targets: np.ndarray
    old: np.ndarray
    mask: np.ndarray
    advantage: np.ndarray

    @property
    def weights(self):
        """One weight per answer on every token; the update is divided by the request's trained tokens."""
        return self.mask * self.advantage[:, None]


def centered_advantage(rewards):
    """The advantage the sampler reports: the group's rewards centred and divided by their spread."""
    rewards = np.asarray(rewards, np.float64)
    return (rewards - rewards.mean()) / (rewards.std() + 1e-4)


def shaped_advantage(rewards, lengths):
    """prime-rl grpo.py: reward - pass_rate * weight * length / longest, minus the group mean; uniform groups do not train."""
    rewards, lengths = np.asarray(rewards, np.float64), np.asarray(lengths, np.float64)
    if (rewards == rewards[0]).all():
        return np.zeros(len(rewards))
    shaped = rewards - rewards.mean() * LENGTH_PENALTY * lengths / lengths.max()
    return shaped - shaped.mean()


def trained_windows(mask, chunk):
    """Which windows of *chunk* positions hold a trained token in any of the four trajectories.

    A window none of them trains in weighs every token it holds by zero, so the head's projection and its
    backward over that window produce nothing. The decision reads the whole group, so it is the same on every
    data-parallel row and the collectives of the ones that are run stay in step. A prompt longer than a chunk
    and a padded bucket both leave such windows.
    """
    if mask.shape[1] % chunk:
        raise ValueError("Head chunks must divide the padded length")
    return mask.reshape(mask.shape[0], -1, chunk).any(axis=(0, 2))


def pack(prompt, completions, old, rewards, *, chunk=128, buckets=None):
    """Lay one prompt's group out for the trainer, with the length-shaped advantage it trains on."""
    if not (1 <= len(prompt) <= MAX_PROMPT and chunk > 0 and chunk % 32 == 0):
        raise ValueError("Invalid prompt length or chunk size")
    if len(completions) != GROUP or len(old) != GROUP:
        raise ValueError("Expected four trajectories per prompt")
    rewards = np.asarray(rewards, np.float64)
    if rewards.shape != (GROUP,) or not np.isin(rewards, [0, 1]).all():
        raise ValueError("Expected four binary terminal rewards")
    lengths = [len(row) for row in completions]
    if min(lengths) < 1 or max(lengths) > MAX_NEW:
        raise ValueError("Generated length must be 1 to 8192 inclusive")
    start = len(prompt) - 1
    width = ((start + max(lengths) + chunk - 1) // chunk) * chunk
    if width > MAX_PROMPT + MAX_NEW:
        raise ValueError("Padded sequence exceeds model context")
    if buckets:
        width = next(n for n in buckets if n >= width)
    ids = np.zeros((GROUP, width), np.uint32)
    targets = np.zeros_like(ids)
    behavior = np.zeros_like(ids, np.float32)
    mask = np.zeros_like(ids, np.float32)
    for i, (generated, scores) in enumerate(zip(completions, old, strict=True)):
        tokens = np.asarray([*prompt, *generated])
        if tokens.ndim != 1 or tokens.dtype.kind not in "ui" or tokens.min() < 0 or tokens.max() >= VOCAB:
            raise ValueError("Invalid token ID")
        lp = np.asarray(scores, np.float32)
        if lp.shape != (len(generated),) or not np.isfinite(lp).all() or lp.max() > 0:
            raise ValueError("Missing or invalid behavior log probabilities")
        end = start + len(generated)
        ids[i, :end] = tokens[:-1]
        targets[i, start:end] = generated
        behavior[i, start:end] = lp
        mask[i, start:end] = 1.0
    return Group(ids, targets, behavior, mask, shaped_advantage(rewards, lengths))
