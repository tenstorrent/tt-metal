# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One attention layer's verify pass with the whole block over all T = k + 1 rows (P4,
Qwen38SlotAttention.forward_verify_slots) on the Galaxy (8, 4). Prepared in phase99 Round 6, NOT run yet (run_hw.sh
stage attn_rows_layer; the 4-layer stack on vs off is test_galaxy_gdn_verify.py::test_stack4_attention_slots_on_vs_off).

test_attention_rows_vs_plain_steps[T]: the attention layer of the 4-layer random stack of test_galaxy_slots after a
prefill of three users (the other chips idle), T = 1..5:
- pass 1: forward_verify_slots on T rows per user vs T forward_decode_slots calls from the same block sum: every output
  row bitwise; then each user accepts a different a (sel = a) and the settled block sum equals the per-input path's
  sum after a + 1 inputs, bitwise;
- pass 2 from p + a + 1, reading the block sum from slot a directly (not settled), vs the per-input path from the
  settled sum: every output row bitwise (the stale KV / block rows of pass 1 rewritten before any read);
- timing: eager wall time per call (synced, ATTN_ROWS_CALLS calls) of the rows pass and of the T per-input calls;
  prints ATTN_ROWS_LAYER lines with the time per extra row. Expected [E, p4_study]: rows pass ~0.40-0.55 ms per layer
  flat, +10-25 us per extra row (sparse_sdpa's gather is the unknown); per-input ~0.46 ms per row.
"""

import time

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_attention import verify_attention_rows
from models.demos.qwen38_flash_next.tt.slots import VerifyInputs

ATTN_ROWS_CALLS = 10  # timed calls per path and T


def _chips(t):
    return [ttnn.to_torch(c).float() for c in ttnn.get_device_tensors(t)]


def _setup(mesh_device, k):
    """The stack after a prefill, the block sum's prefix slots for k drafts on its attention layer only (the GDN / PLE
    switches stay off) -> (model, gen, attention layer)."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    gen.prefill_forward(_repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(41)))
    layer = next(layer for layer in model.layers if not layer.is_linear)
    layer.attention_verify_rows = True
    model.prepare_gdn_scan(max(k, 1))
    assert layer.attention_scan_ready
    return model, gen, layer, cfg


def _pass(model, gen, cfg, n, seed, owned):
    """The decode inputs of a pass of n inputs per user at the slots' positions -> the n SlotPass steps."""
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _grid

    g = torch.Generator().manual_seed(seed)
    users = len(gen.slots)
    tokens = torch.randint(10, min(cfg.vocab_size, 2000), (users, n), generator=g)
    active = torch.ones(users, dtype=torch.bool)
    inputs = VerifyInputs(n)
    model.verify_inputs(_grid(model, gen, tokens, 0, shape=(n,)), _grid(model, gen, active, False, torch.bool), inputs)
    steps = [model._decode_pass(s, owned) for s in model.verify_device_sets(inputs, owned)]
    return inputs, steps


def _residual(mesh_device, model, n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, n * model.cols, model.args.dim, generator=g)
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _per_input(att, x, steps, cols, dim):
    """T forward_decode_slots calls -> (outputs per chip [1, 1, T * cols, dim], block sum clones after each input)."""
    outs, sums = [], []
    for t, s in enumerate(steps):
        # forward_decode_slots frees its input: give it a copy. At T = 1 the slice is the whole of x and may share
        # x's buffer (an alias), so freeing it freed x and the rows path then read freed memory (segfault, 2026-11-26).
        part = ttnn.slice(x, (0, 0, t * cols, 0), (1, 1, (t + 1) * cols, dim))
        x_t = ttnn.clone(part)
        if part.buffer_address() != x.buffer_address():
            ttnn.deallocate(part)
        y = att.forward_decode_slots(x_t, s.cos, s.sin, s.rows, s.positions, s.active, qsa=s.qsa)
        outs.append(_chips(y))
        ttnn.deallocate(y)
        sums.append(ttnn.clone(att.indexer._acc))
    return [torch.cat([o[c] for o in outs], dim=2) for c in range(len(outs[0]))], sums


def _rows(att, model, x, steps, owned):
    rows = verify_attention_rows(steps, owned, model.args.max_seq_len)
    y = att.forward_verify_slots(x, rows)
    out = _chips(y)
    ttnn.deallocate(y)
    return out


def _timed(mesh_device, fn):
    fn()
    ttnn.synchronize_device(mesh_device)
    t0 = time.perf_counter()
    for _ in range(ATTN_ROWS_CALLS):
        fn()
    ttnn.synchronize_device(mesh_device)
    return 1e3 * (time.perf_counter() - t0) / ATTN_ROWS_CALLS


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("T", [1, 2, 3, 4, 5])
def test_attention_rows_vs_plain_steps(mesh_device, T):
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _grid

    k = T - 1
    model, gen, layer, cfg = _setup(mesh_device, k)
    att, cols, dim = layer.attention, model.cols, model.args.dim
    users = len(gen.slots)
    accepted = torch.tensor([(u + 1) % T for u in range(users)])  # different a per user
    for p in range(2):
        owned = []
        inputs, steps = _pass(model, gen, cfg, T, seed=10 + p, owned=owned)
        x = _residual(mesh_device, model, T, seed=20 + p)
        start = ttnn.clone(att.indexer._acc)
        start_ahead = ttnn.clone(att.indexer._acc_ahead)
        sel_now = model.gdn_selection.values.clone()
        if p:  # the per-input path from the settled sum; the rows path then reads slot a directly
            model.settle_gdn_slots()
        want, sums = _per_input(att, x, steps, cols, dim)
        ttnn.copy(start, att.indexer._acc)
        ttnn.copy(start_ahead, att.indexer._acc_ahead)
        model.gdn_selection.write(sel_now)
        got = _rows(att, model, x, steps, owned)
        differ = [c for c in range(len(got)) if not torch.equal(got[c], want[c])]
        assert not differ, f"T={T} pass {p}: output rows differ on chips {differ[:8]}"
        # Accept a per user: the settled block sum is the per-input path's after a + 1 inputs.
        kept = accepted + 1
        sel = _grid(model, gen, accepted, 0)
        model.gdn_selection.write(sel)
        ahead = ttnn.clone(att.indexer._acc_ahead)
        live = ttnn.clone(att.indexer._acc)
        model.settle_gdn_slots()
        settled = _chips(att.indexer._acc)
        for u, s in enumerate(gen.slots):
            want_sum = _chips(sums[int(accepted[u])])[s]
            assert torch.equal(settled[s], want_sum), f"T={T} pass {p} user {u}: settled block sum (a={accepted[u]})"
        ttnn.copy(live, att.indexer._acc)  # unsettled again: the next pass reads slot a
        ttnn.copy(ahead, att.indexer._acc_ahead)
        model.gdn_selection.write(sel)
        model.slots.position += _grid(model, gen, kept, 0)
        for t in [start, start_ahead, ahead, live, x, *sums, *owned]:
            ttnn.deallocate(t)
        inputs.free()
    model.settle_gdn_slots()

    owned = []
    inputs, steps = _pass(model, gen, cfg, T, seed=99, owned=owned)
    x = _residual(mesh_device, model, T, seed=98)
    rows = verify_attention_rows(steps, owned, model.args.max_seq_len)

    def rows_pass():
        ttnn.deallocate(att.forward_verify_slots(x, rows))

    def per_input():
        # T = 1: x is the one input. A full-range ttnn.slice returns a new Python tensor sharing x's buffer, so an
        # `is not x` check does not catch it and the deallocate freed x (Galaxy 2026-11-26, T=1 TT_FATAL).
        for t, s in enumerate(steps):
            x_t = x if T == 1 else ttnn.slice(x, (0, 0, t * cols, 0), (1, 1, (t + 1) * cols, dim))
            ttnn.deallocate(att.forward_decode_slots(x_t, s.cos, s.sin, s.rows, s.positions, s.active, qsa=s.qsa))
            if T > 1:
                ttnn.deallocate(x_t)

    rows_ms, per_input_ms = _timed(mesh_device, rows_pass), _timed(mesh_device, per_input)
    print(
        f"ATTN_ROWS_LAYER T={T}: rows pass {rows_ms:.3f} ms, {T} per-input calls {per_input_ms:.3f} ms "
        f"[eager, synced, one attention layer]; per extra row: rows {(rows_ms / T) * 1e3:.0f} us average over the "
        f"pass (subtract T=1 for the marginal), per-input {per_input_ms / T * 1e3:.0f} us"
    )
    for t in [x, *owned]:
        ttnn.deallocate(t)
    inputs.free()
    print(f"ATTN_ROWS_LAYER T={T}: rows == per-input steps bitwise (2 passes, settled sums at a = {accepted.tolist()})")
