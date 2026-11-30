# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gumbel-coupled speculative decoding of sampled requests on the Galaxy (TEN-146, tt/gumbel_coupling.py), on the
bounded random-weight stack of test_galaxy_slots (layers 0-3) with a random MTP head (test_galaxy_mtp._mtp_state), k = 3.

test_gumbel_spec_galaxy:
- the device noise: DeviceSampler._token_bits on probe ids equals the host's token_bits bit for bit (uint32 xor, logical
  right shift and multiply on device), and _token_noise equals token_gumbel to a few fp32 ulps (ttnn.log);
- speculative == plain: seeded sampled requests (generation_config: T 1.0, top-k 20, top-p 0.95), eager speculative
  (Gumbel-coupled verify rows and draft 1) vs plain sampled decode with the device's token-keyed draw
  (generate_sampled, device_sampling on): identical users printed; most users must be identical (the one-pass verify
  pass's dense blocks see 4 (k + 1) rows per call, so a near-tie may round differently, as for greedy in
  test_galaxy_speculative; the scheme itself is exact: tests/test_gumbel_coupling.py);
- a greedy user in a sampled batch keeps the greedy speculative tokens; a seeded rerun repeats;
- traced (the gumbel variant captured by the warm-up) == eager bit for bit; every sampled step replays the gumbel
  variant, all-greedy steps the greedy traces, nothing captured after the warm-up; the step split and per-depth
  acceptance are printed.
"""

import numpy as np
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_mtp import _mtp_state
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
from models.demos.qwen38_flash_next.tt.device_sampling import (
    DRAW_WIDTH,
    key_words,
    step_key,
    token_bits,
    token_gumbel,
    token_key_lanes,
)
from models.demos.qwen38_flash_next.tt.sampling import UserParams
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

K = 3
SAMPLED = UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=4321)  # the checkpoint's generation_config, seeded
IDENTICAL_SHARE = 2 / 3
NOISE_ULPS = 8  # ttnn.log vs torch.log, twice, in fp32


def _probe_noise(model):
    """The device's token hash and noise on probe ids vs the host emulation."""
    sampler = model.coupled_rows(K + 1).verify
    rows, users = model.rows, sampler.users
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, model.vocab, (rows, users, DRAW_WIDTH), generator=g)
    keys = [step_key(12345 + r, 1000 + u) for r in range(rows) for u in range(users)]
    sampler._write("keys", token_key_lanes(keys).reshape(rows, users, 2 * DRAW_WIDTH))
    ids_dev = ttnn.from_torch(
        ids.reshape(rows, 1, users, DRAW_WIDTH),
        dtype=ttnn.uint32,
        layout=ttnn.TILE_LAYOUT,
        device=model.mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(model.mesh, mesh_shape=(model.rows, model.cols), dims=(0, None)),
    )
    owned = []

    def own(t):
        owned.append(t)
        return t

    try:
        bits_dev = sampler._token_bits(ids_dev, own)
        noise_dev = sampler._token_noise(ids_dev, own)
        compose = ttnn.ConcatMesh2dToTensor(model.mesh, mesh_shape=(model.rows, model.cols), dims=(0, 1))
        bits = ttnn.to_torch(bits_dev, mesh_composer=compose).reshape(rows, model.cols, users, DRAW_WIDTH)[:, 0]
        noise = ttnn.to_torch(noise_dev, mesh_composer=compose).reshape(rows, model.cols, users, DRAW_WIDTH)[:, 0]
    finally:
        for t in (*owned, ids_dev):
            ttnn.deallocate(t)
    lo, hi = key_words(keys)
    lo, hi = lo.reshape(rows, users, 1), hi.reshape(rows, users, 1)
    want_bits = torch.from_numpy(token_bits(lo, hi, ids.numpy()).astype(np.int64))
    got_bits = bits.long() & 0xFFFFFFFF
    want_noise = token_gumbel(lo, hi, ids.numpy())
    err = ((noise.float() - want_noise).abs() / torch.finfo(torch.float32).eps / want_noise.abs().clamp(min=1)).max()
    print(
        f"device hash: {int((got_bits == want_bits).sum())}/{want_bits.numel()} equal; noise max error {err:.1f} ulps"
    )
    assert torch.equal(got_bits, want_bits), "the device's token hash differs from the host's"
    assert float(err) <= NOISE_ULPS, f"the device's token noise is {err:.1f} ulps from the host's"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_gumbel_spec_galaxy(mesh_device):
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import NEW_TOKENS, _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    model, _, cfg = _model(mesh_device)
    _, sd = _mtp_state(cfg)
    model.load_mtp(StateDictCheckpoint(sd))
    assert model.spec_gumbel, "QWEN38_SPEC_GUMBEL is on by default"
    model.device_sampling = True  # the plain reference draws on device with the same token-keyed noise
    _probe_noise(model)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(83))
    n = len(prompts)

    plain = gen.generate_sampled(prompts, NEW_TOKENS, SAMPLED)
    eager = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp", sampling=SAMPLED)
    stats = dict(gen.last_spec_stats)
    same = (eager.tokens == plain.tokens).all(dim=1)
    print(f"plain {plain.decode_steps} steps, speculative {eager.decode_steps}; identical users {same.tolist()}")
    print(f"acceptance by depth {stats['acceptance_by_depth']}, tokens/step mean user {stats['tokens_per_step_mean']}")
    print(f"plain sampler paths {gen.sampler.take_path_counts()}; last coverage re-draws {model.last_coupled_fixed}")
    assert bool(same.float().mean() >= IDENTICAL_SHARE), "speculative sampled tokens differ from plain for most users"

    again = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp", sampling=SAMPLED)
    assert torch.equal(again.tokens, eager.tokens), "a seeded rerun differs"
    greedy = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp")
    mixed = gen.generate_speculative(
        prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp", sampling=[SAMPLED] * (n - 1) + [UserParams()]
    )
    assert torch.equal(mixed.tokens[n - 1], greedy.tokens[n - 1]), "a greedy user in a sampled batch changed"
    mixed_same = (mixed.tokens[: n - 1] == eager.tokens[: n - 1]).all(dim=1)
    print(f"mixed batch: sampled users as in the all-sampled run {mixed_same.tolist()}")

    gen.trace, gen.spec_tokens, gen.spec_sampled = True, K, True
    traced = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp", sampling=SAMPLED)
    verify = gen._verify_traces[K]
    assert verify.gumbel, "the traces captured the gumbel variant"
    print(f"traced: replays {verify.replays}, gumbel {verify.gumbel_replays}, trace bytes {verify.trace_bytes}")
    print(f"split (sampled, last 8 steps): {verify.split_summary(8)}")
    assert torch.equal(traced.tokens, eager.tokens), "traced coupled speculative tokens differ from eager"
    assert verify.gumbel_replays == traced.decode_steps, "a sampled step did not replay the gumbel variant"
    widths = set(verify.traces)
    traced_greedy = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp")
    print(f"split (greedy, last 8 steps): {verify.split_summary(8)}")
    assert torch.equal(traced_greedy.tokens, greedy.tokens), "traced greedy speculative tokens differ from eager"
    assert verify.gumbel_replays == traced.decode_steps, "an all-greedy step replayed the gumbel variant"
    traced_mixed = gen.generate_speculative(
        prompts, NEW_TOKENS, K, stop_at_eos=False, drafter="mtp", sampling=[SAMPLED] * (n - 1) + [UserParams()]
    )
    assert torch.equal(traced_mixed.tokens, mixed.tokens), "traced mixed batch differs from eager"
    assert set(verify.traces) == widths, "a trace was captured after the warm-up"
    gen.release_trace()
