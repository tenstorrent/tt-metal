# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import random

import pytest


def _run(monkeypatch, s, seed):
    """Two generate calls from a new seed. Returns the completions, the seed lists sent to each prefill, and the seeds
    that the SeedManager of each submesh holds after it."""
    s._worker._seed_rng = random.Random(seed)
    prefill, sent, held = s.generator.prefill_forward_text, [], []

    def spy(*args, **kwargs):
        out = prefill(*args, **kwargs)
        seeds = getattr(kwargs.get("sampling_params"), "seed", None)
        if seeds is not None:  # The generator's own warm-up prefill has no seed.
            sent.append(list(seeds))
            held.append([u for m in s.models for u in m.sampling.seed_manager.seeds[:2]])
        return out

    monkeypatch.setattr(s.generator, "prefill_forward_text", spy)
    prompt = s.tokenizer.encode("Write a short story about a cat.")
    completions = [s.generate_tokens([prompt] * 2 * len(s.submeshes), max_new_tokens=32) for _ in range(2)]
    monkeypatch.undo()
    return completions, sent, held


# One sampler for each mesh: a second open of a [1, 2] mesh in one process crashes.
@pytest.mark.requires_device
@pytest.mark.timeout(600)
@pytest.mark.parametrize("mesh_shape", [(1, 1), pytest.param((1, 2), marks=pytest.mark.multi_device)])
def test_seed_makes_sampling_repeatable(monkeypatch, skip_if_host_too_small, mesh_shape):
    from _ttt_sampler_utils import open_sampler

    skip_if_host_too_small(mesh_shape, "the seeded sampler")
    with open_sampler(
        dummy_weights=False, mesh_shape=mesh_shape, max_batch_size=2, temperature=1.0, top_k=32, seed=5
    ) as s:
        assert s._worker._seed_rng.getstate() == random.Random(5).getstate()
        _run(monkeypatch, s, seed=0)  # The first call also warms up the sampling, which takes seeds.
        first = _run(monkeypatch, s, seed=7)
        repeat = _run(monkeypatch, s, seed=7)
        other = _run(monkeypatch, s, seed=8)
    assert first == repeat
    assert first[0] != other[0]
    _, sent, held = first
    assert held == sent, "each submesh must get its part of the seed list"
    assert len({tuple(seeds) for seeds in sent}) == len(sent), "each call needs new seeds"
    assert all(len(set(seeds)) == len(seeds) for seeds in sent), "each slot needs its own seed"
