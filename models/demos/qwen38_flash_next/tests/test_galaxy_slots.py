# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One user per chip (tt/slots.py) on the Galaxy: Qwen38FlashNextModel(slot_users=True) with independent users.

A bounded stack with random weights (layers 0-3: GDN, GDN + PLE, GDN, attention; 64 experts, a small n-gram
vocabulary, the QSA budget lowered to 256 on both sides) against HF Qwen4ExpForCausalLM run on each user's own
sequence. The scenario covers what serving needs:
- a single short user, below the QSA budget, whose decode takes the dense row without scoring the blocks,
- users of different lengths in different rows and columns prefilled together, in chunks of 128 (each drops out
  after its prompt; the last-token logits of each must match HF),
- decode with every user at its own position,
- a new user prefilled while the others wait (their state must survive), then decoding with them,
- a slot reused by a new, longer user (nothing of the old one may leak),
- a slot reused by a shorter user above the QSA budget, decoding across block boundaries: the cache rows, pooled
  blocks and running block sum the old user left past the new prompt, and its GDN / PLE state, must not reach it,
- a long user whose decode crosses into the next QSA width (traced: a second trace).
Decode runs eagerly or on captured traces (tt/slot_trace.py: the prefills between replays must not disturb them).

test_trace_capture_keeps_state: a capture in the middle of a multi-user session (its all-inactive warm-up step and
the capture itself) must leave every persistent state as it found it: KV and QSA block caches, the running block sums,
GDN and PLE state, n-gram contexts and slot positions. The first replay must then give the same logits and the same
next state as an eager decode of the same step from the same state.
Hardware only (sparse_sdpa).
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

PCC = 0.99
N_EXPERTS = 64
N_LAYERS = 4
BUDGET = 256
MAX_SEQ_LEN = 1024


def _check(actual, expected, what):
    p = pcc(actual, expected)
    print(f"{what}: PCC {p:.6f}")
    assert p >= PCC, f"{what}: PCC {p:.6f} < {PCC}"


def _model(mesh_device):
    """The bounded random-weight stack, one user per chip, and its HF reference -> (model, hf_model, cfg)."""
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=MAX_SEQ_LEN)
    args.moe_num_experts = N_EXPERTS
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, indexer_budget=BUDGET)
    hf_model = ref.causal_lm(cfg, N_LAYERS)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=N_LAYERS,
        text_config=cfg,
        indexer_cfg=replace(IndexerConfig.from_args(args), budget=BUDGET),
        prefill_chunk=PREFILL_CHUNK,
        slot_users=True,
    )
    return model, hf_model, cfg


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("decode_mode", ["eager", "traced"])
def test_slots_match_hf_per_user(mesh_device, decode_mode):
    model, hf_model, cfg = _model(mesh_device)
    g = torch.Generator().manual_seed(5)
    steps = 3
    traced = SlotDecodeTrace(model) if decode_mode == "traced" else None
    decode_step = model.decode_slots if traced is None else traced.decode

    def sequence(length):
        return torch.randint(0, cfg.vocab_size, (length + 5 * steps,), generator=g)  # up to 5 rounds of steps

    def reference(seq):
        return ref.run_causal_lm(hf_model, seq[None])[0]  # [len, vocab]

    # 0. A single user below the budget: its decode width is block_topk, so decode skips the block scoring (dense).
    short = sequence(100)
    short_ref = reference(short)
    out = model.prefill_slots({2: short[:100]})
    _check(out[2], short_ref[99], "slot 2 prefill 100 (alone, below the budget)")
    rows, cols = mesh_device.shape
    for p in range(100, 102):
        tokens = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        tokens[divmod(2, cols)], active[divmod(2, cols)] = short[p], True
        logits = decode_step(tokens, active)
        _check(logits[divmod(2, cols)], short_ref[p], f"decode below the budget: slot 2 at {p}")
    model.slots.free(2)

    # 1. Users of different lengths, rows and columns, prefilled together (several chunks; above the QSA budget).
    first = {0: 300, 5: 130, 18: 384, 31: 200}  # slot -> prompt length
    seqs = {s: sequence(n) for s, n in first.items()}
    refs = {s: reference(q) for s, q in seqs.items()}
    out = model.prefill_slots({s: seqs[s][:n] for s, n in first.items()})
    assert set(out) == set(first)
    for s, n in first.items():
        _check(out[s], refs[s][n - 1], f"slot {s} prefill {n}")

    pos = dict(first)  # next position of each live user

    def decode(slots, what):
        rows, cols = mesh_device.shape
        tokens = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        for s in slots:
            tokens[divmod(s, cols)] = seqs[s][pos[s]]
            active[divmod(s, cols)] = True
        logits = decode_step(tokens, active)
        for s in slots:
            _check(logits[divmod(s, cols)], refs[s][pos[s]], f"{what}: slot {s} at {pos[s]}")
            pos[s] += 1

    # 2. Decode, every user at its own position.
    for i in range(steps):
        decode(first, f"decode {i}")

    # 3. A new user while the others wait, then all of them together.
    seqs[9] = sequence(260)
    refs[9] = reference(seqs[9])
    out = model.prefill_slots({9: seqs[9][:260]})
    _check(out[9], refs[9][259], "slot 9 prefill 260 (others waiting)")
    pos[9] = 260
    for i in range(steps):
        decode([*first, 9], f"decode with slot 9, step {i}")

    # 4. Slot 5 reused by a new, longer user.
    model.slots.free(5)
    seqs[5] = sequence(400)
    refs[5] = reference(seqs[5])
    out = model.prefill_slots({5: seqs[5][:400]})
    _check(out[5], refs[5][399], "slot 5 reused, prefill 400")
    pos[5] = 400
    decode([0, 5, 9, 18, 31], "decode after the reuse")

    # 5. Slot 18 (391 tokens so far) reused by a shorter user above the budget: 290 tokens, 72 complete blocks and a
    # partial one. The old user's KV rows and pooled blocks past position 290 stay in the caches; decode crosses the
    # block boundary at 291, pooling a new block over the old one. Every live user decodes (none waits a step).
    old = pos[18]
    model.slots.free(18)
    seqs[18] = sequence(290)
    refs[18] = reference(seqs[18])
    assert 290 < old and 290 // 4 > BUDGET // 4, "the new user must be shorter and above the budget"
    out = model.prefill_slots({18: seqs[18][:290]})
    _check(out[18], refs[18][289], "slot 18 reused by a shorter user, prefill 290")
    pos[18] = 290
    for i in range(2):
        decode([0, 5, 9, 18, 31], f"decode with the shorter user in a reused slot, step {i}")

    # 6. A user just below 512 tokens: its decode crosses 128 complete blocks, the next QSA width (a new trace).
    seqs[12] = sequence(510)
    refs[12] = reference(seqs[12])
    out = model.prefill_slots({12: seqs[12][:510]})
    _check(out[12], refs[12][509], "slot 12 prefill 510")
    pos[12] = 510
    for i in range(2 * steps):
        decode([0, 5, 9, 12, 18, 31], f"decode across the QSA width, step {i}")
    if traced is not None:
        assert len(traced.traces) >= 2, f"traces of widths {sorted(traced.traces)}: the decode never changed width"
        traced.release()


def _device_state(model):
    """Every persistent device tensor of the users' state: {name: tensor}."""
    out = {}
    for i, layer in enumerate(model.layers):
        att = layer.attention
        if layer.is_linear:
            if hasattr(att, "state_buffers"):  # the GDN of a mesh row's users as one batch
                buffers = att.state_buffers()
            else:
                buffers = [t for rec, convs, carry in att._users for t in (rec, carry, *convs)]
            out.update({f"layer {i} gdn {j}": t for j, t in enumerate(buffers) if t is not None})
        else:
            out.update({f"layer {i} kv {h}": c.rows for h, c in enumerate(att.kv_caches)})
            out[f"layer {i} qsa block cache"] = att.indexer._block_cache
            out[f"layer {i} qsa block sum"] = att.indexer._acc
        if layer.ple is not None:
            if hasattr(layer, "ple_history"):  # one history tensor per mesh row
                out[f"layer {i} ple history"] = layer.ple_history
            else:
                for u, st in enumerate(layer.ple_states):
                    if st.conv_history is not None:
                        out[f"layer {i} ple history {u}"] = st.conv_history
    return out


def _host_state(model):
    out = {"slot positions": model.slots.position.clone(), "slots live": model.slots.live.clone()}
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            for u, st in enumerate(layer.ple_states):
                out[f"layer {i} ngram context {u}"] = torch.as_tensor(st.token_context).clone()
    return out


def _snapshot(model):
    """Host copies of the whole state: {name: tensor}."""
    snap = {}
    for name, t in _device_state(model).items():
        wide = ttnn.typecast(t, ttnn.bfloat16) if t.dtype == ttnn.fp8_e4m3 else t
        # Chip by chip: the state tensors have any per-chip shape (per_device needs leading dims of 1).
        snap[name] = torch.stack([ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(wide)])
        if wide is not t:
            ttnn.deallocate(wide)
    snap.update(_host_state(model))
    return snap


def _assert_same(a, b, what):
    assert a.keys() == b.keys(), f"{what}: state names differ"
    differ = [k for k in a if not torch.equal(a[k], b[k])]
    assert not differ, f"{what}: {len(differ)} states changed, e.g. {differ[:5]}"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_trace_capture_keeps_state(mesh_device):
    model, _, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(7)
    # A session in progress: users of different lengths (one above the QSA budget), a few eager decode steps, then a
    # new user prefilled while the others wait. Slots 2 and 30 stay empty.
    lengths = {0: 300, 5: 130, 9: 260, 18: 384, 31: 200}
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + 8,), generator=g) for s, n in lengths.items()}
    model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items() if s != 9})

    def step_inputs(slots):
        tokens = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        for s in slots:
            rc = divmod(s, cols)
            tokens[rc] = seqs[s][int(model.slots.position[rc])]
            active[rc] = True
        return tokens, active

    for _ in range(2):
        model.decode_slots(*step_inputs([0, 5, 18, 31]))
    model.prefill_slots({9: seqs[9][:260]})
    tokens, active = step_inputs(lengths)

    # Eager reference of the next step, then the state rolled back to before it.
    before = _snapshot(model)
    device = _device_state(model)
    saved = {k: ttnn.clone(t) for k, t in device.items()}
    host = _host_state(model)
    eager = model.decode_slots(tokens, active)
    after_eager = _snapshot(model)
    for k, t in device.items():
        ttnn.copy(saved[k], t)
        ttnn.deallocate(saved[k])
    model.slots.position.copy_(host["slot positions"])
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            for u, st in enumerate(layer.ple_states):
                st.token_context = host[f"layer {i} ngram context {u}"].clone()
    _assert_same(_snapshot(model), before, "rolled back")

    # The capture (warm-up step and capture) leaves the state as it was.
    traced = SlotDecodeTrace(model)
    try:
        traced._capture(model.decode_width(active))
        _assert_same(_snapshot(model), before, "after the capture")
        # The first replay: the eager step's logits and next state.
        replayed = traced.decode(tokens, active)
        for s in lengths:
            rc = divmod(s, cols)
            assert torch.equal(replayed[rc], eager[rc]), f"slot {s}: replay logits differ from eager"
        _assert_same(_snapshot(model), after_eager, "after the first replay")
    finally:
        traced.release()
