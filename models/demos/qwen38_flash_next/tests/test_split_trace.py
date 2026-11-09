# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced row-split prefill steps (tt/split_trace.py) on the Galaxy: bit-exact equal to the eager
split.

Two copies of test_slot_split_prefill's bounded random-weight stack on one mesh: one runs prefill_slot_split eagerly,
the other with trace_split on. Both get the same prompts in the same order, and after every prompt the last-token
logits and the whole state the split writes (every attention layer's KV caches, QSA block cache and running block sum;
every GDN layer's user state and conv carries; the PLE histories and n-gram contexts) must be bit-identical. The traced
model runs the serving warm-up first (warm_up_prefill, split tracing off): every program variant a prefill can run has
run before any capture, so no trace is ever released (a variant new after a capture raises, ensure_warm).

The prompts (budget 1024, 128 tokens per row and step: steps start at 0, 1024, 2048 for all three lengths, so they
share their keys):
1. 2109 tokens into slot 6 (column 2), last step padded: eager, then its three steps are captured (the capture must
   not change the state);
2. the same again: every step replays;
3. 3072 tokens into slot 13 (column 1, its slot hook warmed by the warm-up): every step replays;
4. the same again, 5. 2150 tokens into slot 6 (another prompt end in the last step), 6. 3072 tokens into slot 13
   (unpadded): every step replays.
Hardware only (sparse_sdpa).
"""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_slot_split_prefill import _model
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

PROMPTS = [(6, 2109, 0), (6, 2109, 0), (13, 3072, 1), (13, 3072, 1), (6, 2150, 2), (13, 3072, 3)]  # (slot, n, seed)


def _raw(mesh_device, t):
    return ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1))
    )


def _state(model, mesh_device):
    """{name: host copy} of every device tensor a slot split writes, plus the host n-gram contexts."""
    out = {}
    for i, layer in enumerate(model.layers):
        if layer.is_linear:
            for j, t in enumerate(layer.attention.state_buffers()):
                out[f"layer {i} gdn {j}"] = _raw(mesh_device, t)
        else:
            attn = layer.attention
            for g, cache in enumerate(attn.kv_caches):
                out[f"layer {i} kv {g}"] = _raw(mesh_device, cache.rows)
            out[f"layer {i} block cache"] = _raw(mesh_device, attn.indexer._block_cache)
            out[f"layer {i} block sum"] = _raw(mesh_device, attn.indexer._acc)
        if layer.ple is not None:
            out[f"layer {i} ple history"] = _raw(mesh_device, layer.ple_history)
            for c, state in enumerate(layer.ple_states):
                out[f"layer {i} ngram context {c}"] = state.token_context.clone()
    return out


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_traced_split_equals_eager(mesh_device):
    eager, _, cfg = _model(mesh_device)
    traced, _, _ = _model(mesh_device)
    eager.trace_split, traced.trace_split = False, True
    sequences = {}
    for _, n, seed in PROMPTS:
        g = torch.Generator().manual_seed(100 + seed)
        sequences[seed] = torch.randint(0, cfg.vocab_size, (n,), generator=g)

    def free_all(model):  # the previous prompt's user: the split refuses while another slot holds a live user
        for s in range(model.slots.n_slots):
            model.slots.free(s)

    eager.warm_up_prefill()  # the same warm-up as the traced model: identical state in every slot before the prompts
    expected = []
    for slot, n, seed in PROMPTS:
        free_all(eager)
        logits = eager.prefill_slot_split(slot, sequences[seed][:n])
        expected.append((logits, _state(eager, mesh_device)))

    traced.trace_split = False  # the serving warm-up: every variant runs before any capture, nothing is captured
    traced.warm_up_prefill()
    traced.trace_split = True
    replays_before = 0
    for k, ((slot, n, seed), (logits_e, state_e)) in enumerate(zip(PROMPTS, expected)):
        free_all(traced)
        logits_t = traced.prefill_slot_split(slot, sequences[seed][:n])
        events = traced.split_trace.events()
        replayed = events["replays"] - replays_before
        replays_before = events["replays"]
        print(f"prompt {k + 1}: slot {slot}, {n} tokens: {replayed} step(s) replayed, {events}")
        assert torch.equal(logits_t, logits_e), f"prompt {k + 1}: last-token logits differ from the eager split"
        state_t = _state(traced, mesh_device)
        different = [name for name in state_e if not torch.equal(state_t[name], state_e[name])]
        assert not different, f"prompt {k + 1}: state differs from the eager split: {different}"
        assert replayed == (3 if k >= 1 else 0), f"prompt {k + 1}: {replayed} replayed steps"
    events = traced.split_trace.events()
    assert events["captures"] == 3 and events["releases"] == 0, events
    traced.split_trace.release()
