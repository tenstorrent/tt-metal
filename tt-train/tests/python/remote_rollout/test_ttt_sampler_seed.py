# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest


def _run(monkeypatch, mesh_shape, seed):
    """Two generate calls. Returns the completions, the seed lists sent to each prefill, and the seeds that the
    SeedManager of each submesh holds after it."""
    from _ttt_sampler_utils import open_sampler

    with open_sampler(
        dummy_weights=False, mesh_shape=mesh_shape, max_batch_size=2, temperature=1.0, top_k=32, seed=seed
    ) as s:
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


@pytest.mark.timeout(0)
@pytest.mark.parametrize("mesh_shape", [(1, 1), (1, 2)])
def test_seed_makes_sampling_repeatable(monkeypatch, mesh_shape):
    import ttnn
    from ttnn.device import is_blackhole

    if not is_blackhole() or len(ttnn.get_device_ids()) < mesh_shape[0] * mesh_shape[1]:
        pytest.skip(f"needs {mesh_shape[0] * mesh_shape[1]} Blackhole chips")
    first = _run(monkeypatch, mesh_shape, seed=7)
    _, sent, held = first
    assert held == sent, "each submesh must get its part of the seed list"
    assert len({tuple(seeds) for seeds in sent}) == len(sent), "each call needs new seeds"
    assert all(len(set(seeds)) == len(seeds) for seeds in sent), "each slot needs its own seed"
    assert _run(monkeypatch, mesh_shape, seed=7) == first
