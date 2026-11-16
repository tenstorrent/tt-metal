# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The slot prefill's GDN with a row's users in one pass (Qwen38GatedDeltaNet.forward_prefill_users, the default)
against one pass per user (forward_prefill_rows, QWEN38_GDN_ROW_PREFILL=0), on the Galaxy.

The bounded random-weight stack of test_galaxy_slots.py (layers 0-3) runs the same scenario both ways, from a reset
model each time: users of different lengths in different rows and columns prefilled together in chunks (each drops
out after its prompt), decode, then new users prefilled into a free slot and a reused slot while the others wait
(their state, including the decode conv window that moved on since their prefill, must not change), and decode of
everyone again. Every prefill's and decode step's logits, and every user's GDN recurrent state, conv windows and conv
carry at the end, must be bit-identical between the two paths: the row pass runs every op that depends on the token
count per user (in-projection, conv), so a near match would hide a real difference, which the real checkpoint
amplifies through its 48 layers. Two pass sizes: the stack's 128-token passes, and the benchmark's 1024-token passes
with ~4K-token prompts. Hardware only (sparse_sdpa).
"""

import os

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model

# (prefill pass in tokens per user or None for the stack's own, prompt length multiplier): the stack's passes, and the
# benchmark's 1024-token passes with the longest prompt at 384 * 11 + 8 = 4232 tokens (bench ISL 4224).
PASSES = {"stack": (None, 1), "bench_1024": (1024, 11)}


def _chips(t):
    """Every chip's copy of t, stacked in mesh order."""
    return torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)])


def _scenario(model, cfg, scale):
    """-> [(what, logits)], {name: GDN state tensor} of the scenario."""
    rows, cols = model.rows, model.cols
    g = torch.Generator().manual_seed(11)
    out = []

    def decode(seqs, steps):
        for _ in range(steps):
            tokens = torch.zeros(rows, cols, dtype=torch.long)
            active = torch.zeros(rows, cols, dtype=torch.bool)
            for s, seq in seqs.items():
                chip = divmod(s, cols)
                tokens[chip] = seq[int(model.slots.position[chip])]
                active[chip] = True
            logits = model.decode_slots(tokens, active)
            out.append((f"decode at {model.slots.position[active].tolist()}", logits[active]))

    first = {0: 300, 5: 130, 6: 64, 18: 384, 31: 200}  # slot -> prompt length; 5 and 6 share a row
    first = {s: n * scale for s, n in first.items()}
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + 8,), generator=g) for s, n in first.items()}
    logits = model.prefill_slots({s: seqs[s][:n] for s, n in first.items()})
    out += [(f"prefill slot {s}", logits[s]) for s in sorted(first)]
    decode(seqs, 2)
    # New users while the others wait: slot 7 (a free chip of the row of 5 and 6) and slot 18 reused, shorter.
    model.slots.free(18)
    second = {7: 200 * scale, 18: 96 * scale}
    for s, n in second.items():
        seqs[s] = torch.randint(0, cfg.vocab_size, (n + 8,), generator=g)
    logits = model.prefill_slots({s: seqs[s][:n] for s, n in second.items()})
    out += [(f"second prefill slot {s}", logits[s]) for s in sorted(second)]
    decode(seqs, 2)

    state = {}
    for i, layer in enumerate(model.layers):
        if not layer.is_linear:
            continue
        a = layer.attention
        state[f"layer {i} recurrent"] = _chips(a._row_rec)
        state[f"layer {i} carry"] = _chips(a._row_carry)
        for k, w in enumerate(a._row_conv):
            state[f"layer {i} conv {k}"] = _chips(w)
    return out, state


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("passes", list(PASSES))
def test_row_prefill_matches_per_user(mesh_device, passes):
    chunk, scale = PASSES[passes]
    if chunk is None:
        model, _, cfg = _model(mesh_device)
    else:
        longest = 384 * scale + 8
        model, _, cfg = _model(mesh_device, prefill_chunk=chunk, max_seq_len=-(-(longest + 64) // 1024) * 1024)
    print(f"row test: prefill_chunk {model.prefill_chunk}, prompt lengths x{scale}")
    results = {}
    saved = os.environ.get("QWEN38_GDN_ROW_PREFILL")
    try:
        for mode in ("0", "1"):
            os.environ["QWEN38_GDN_ROW_PREFILL"] = mode
            model.reset_state()
            for s in range(model.slots.n_slots):
                model.slots.free(s)
            results[mode] = _scenario(model, cfg, scale)
    finally:
        if saved is None:
            os.environ.pop("QWEN38_GDN_ROW_PREFILL", None)
        else:
            os.environ["QWEN38_GDN_ROW_PREFILL"] = saved
    (per_user, state_u), (per_row, state_r) = results["0"], results["1"]
    assert [w for w, _ in per_user] == [w for w, _ in per_row]
    # Every check is printed before any assertion, so one failure still shows the whole picture (by length, step,
    # reuse, state).
    failed = []
    for (what, a), (_, b) in zip(per_user, per_row):
        same = bool(torch.equal(a, b))
        diff = float((a.float() - b.float()).abs().max())
        print(f"{what}: bit-identical {same}, PCC {pcc(a, b):.6f} (per row vs per user), max |diff| {diff:.4g}")
        if not same:
            failed.append(f"{what}: max |diff| {diff:.4g}")
    for name in state_u:
        same = bool(torch.equal(state_r[name], state_u[name]))
        print(f"{name}: bit-identical {same}, PCC {pcc(state_r[name], state_u[name]):.6f}")
        if not same:
            failed.append(name)
    assert not failed, f"{len(failed)} check(s) not bit-identical: " + "; ".join(failed)
