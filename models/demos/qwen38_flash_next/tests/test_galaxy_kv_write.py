# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The attention decode's KV write per head from the head-transposed k / v (QWEN38_KV_WRITE_TRANSPOSED, on by default:
Qwen38SlotAttention._write_kv) against the old head slices on dim 2, on the Galaxy (8, 4). Prepared in phase99 Round 6,
NOT run yet (run_hw.sh stage kv_write_stack4).

test_stack4_kv_write_transposed_vs_head_slices: the 4-layer random stack of test_galaxy_slots after a prefill of three
users, KV_WRITE_STEPS eager greedy decode steps with the old path, then (state restored) with the transposed one: the
same picks and the same state bit for bit (the steps read the rows the earlier steps wrote); prints KV_WRITE_STACK4
lines with the attention layer's time per step on both paths. Expected [D, p4_study row 9]: about -29 us per attention
layer and step (head 1's untilize / slice / tilize pairs replaced by one transpose per tensor), i.e. ~-0.35 ms per
48-layer step (12 attention layers).
"""

import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy

KV_WRITE_STEPS = 8


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_stack4_kv_write_transposed_vs_head_slices(mesh_device):
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import (
        _model,
        _restore_state,
        _save_state,
        _session_state,
    )
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    first = gen.prefill_forward(_repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(41)))
    first = first.argmax(dim=-1)
    slots = list(gen.slots)
    active = torch.ones(len(slots), dtype=torch.bool)
    saved = _save_state(model)
    attn_layers = [layer for layer in model.layers if not layer.is_linear]
    attn_ms = []

    def timed(fn):
        def wrapper(*args, **kwargs):
            ttnn.synchronize_device(mesh_device)
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            ttnn.synchronize_device(mesh_device)
            attn_ms.append(1e3 * (time.perf_counter() - t0))
            return out

        return wrapper

    def run(transposed):
        for layer in attn_layers:
            layer.attention.kv_write_transposed = transposed
            layer.attention.forward_decode_slots = timed(layer.attention.forward_decode_slots)
        attn_ms.clear()
        picks, tokens = [], first
        try:
            for _ in range(KV_WRITE_STEPS):
                tokens = torch.as_tensor(gen.decode_forward(tokens, active=active, greedy=True)).reshape(-1)
                picks.append(tokens.clone())
        finally:
            for layer in attn_layers:
                del layer.attention.forward_decode_slots  # back to the class method
        # The first step compiles: the time per step over the rest.
        per_step = sum(attn_ms[len(attn_layers) :]) / max(1, KV_WRITE_STEPS - 1)
        return torch.stack(picks), _session_state(model, slots), per_step

    old_picks, old_state, old_ms = run(transposed=False)
    _restore_state(model, saved)
    new_picks, new_state, new_ms = run(transposed=True)
    print(
        f"KV_WRITE_STACK4: attention layer per decode step {old_ms:.3f} ms (head slices) -> {new_ms:.3f} ms "
        f"(transposed), {1e3 * (new_ms - old_ms):+.0f} us [eager, synced, {len(attn_layers)} attention layer(s)]"
    )
    assert torch.equal(new_picks, old_picks), f"picks: transposed {new_picks.tolist()} head slices {old_picks.tolist()}"
    differ = [n for n in old_state if not torch.equal(new_state[n], old_state[n])]
    assert not differ, f"state differs between the KV write paths: {differ[:6]}"
    print("KV_WRITE_STACK4 transposed == head slices: picks and state bitwise")
