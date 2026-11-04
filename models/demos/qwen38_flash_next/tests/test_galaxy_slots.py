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
GDN and PLE state, n-gram contexts and slot positions. Replays with different active masks (every user, then subsets
with the others waiting) must each give the same logits and the same next state as an eager decode of the same step
from the same state, and a waiting user's KV rows and QSA blocks must not change.

test_paused_users_keep_their_state: users that skip several decode steps (eager or replayed, with the fused GDN
recurrence or without), while users of their rows decode, a new user is prefilled next to them and a slot of their row
is reused, keep their GDN recurrent state, conv windows and carries, their PLE conv history and their n-gram context bit
for bit, and decode correctly (against HF) when they resume.

test_qsa_store_of_inactive_and_completing_users: one decode step (eager or a traced replay) with users that complete a
QSA block, users in the middle of one and live users that skip the step (one of them would complete a block). Only the
completing users' block row may change, matching the block a prefill of the same tokens pools, and the skipped users'
block cache and running block sum must not change.

test_traced_decode_alternating_prefill: rounds of a slot reused by a new user, alternating two prompt lengths, each
followed by traced decode steps of every user (checked against HF), while another user's decode crosses into the next
QSA width. A prefill of a program variant not yet run releases the traces (tt/model.py ensure_warm); once both
lengths have run, a round must not release them again, and a width is captured again only after such a release.
Hardware only (sparse_sdpa).
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device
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
    model.strict_warm_keys = True  # a program compiled while a decode trace exists fails the test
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
        widths = sorted(set(traced.captured))
        assert len(widths) >= 2, f"traces of widths {widths}: the decode never changed width"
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

    def eager_reference(tokens, active):
        """An eager decode of the step from the current state -> (logits, state after it); the state is then rolled
        back to before the step (and checked)."""
        before = _snapshot(model)
        device = _device_state(model)
        saved = {k: ttnn.clone(t) for k, t in device.items()}
        host = _host_state(model)
        logits = model.decode_slots(tokens, active)
        after = _snapshot(model)
        for k, t in device.items():
            ttnn.copy(saved[k], t)
            ttnn.deallocate(saved[k])
        model.slots.position.copy_(host["slot positions"])
        for i, layer in enumerate(model.layers):
            if layer.ple is not None:
                for u, st in enumerate(layer.ple_states):
                    st.token_context = host[f"layer {i} ngram context {u}"].clone()
        _assert_same(_snapshot(model), before, "rolled back")
        return logits, after

    # Replays with different active masks: every user, then subsets with the others waiting a step.
    masks = [list(lengths), [0, 18], [5, 9, 31], list(lengths)]
    traced = SlotDecodeTrace(model)
    try:
        for step, users in enumerate(masks):
            tokens, active = step_inputs(users)
            before = _snapshot(model)
            eager, after_eager = eager_reference(tokens, active)
            if step == 0:
                # The capture (warm-up step and capture) leaves the state as it was.
                traced._capture(model.decode_width(active))
                _assert_same(_snapshot(model), before, "after the capture")
            replayed = traced.decode(tokens, active)
            assert len(traced.captured) == 1, f"step {step}: captured again ({traced.captured})"
            for s in users:
                rc = divmod(s, cols)
                assert torch.equal(replayed[rc], eager[rc]), f"step {step}: slot {s}: replay logits differ from eager"
            after = _snapshot(model)
            _assert_same(after, after_eager, f"replay {step} (users {users})")
            # A waiting user's chip keeps its KV rows and QSA blocks and block sum (state tensors are per chip, in
            # mesh order: slot s is chip s).
            for s in set(lengths) - set(users):
                for name in after:
                    if " kv " in name or " qsa " in name:
                        assert torch.equal(after[name][s], before[name][s]), f"step {step}: waiting slot {s}: {name}"
    finally:
        traced.release()


ALTERNATING_ROUNDS = 6
ALTERNATING_LENGTHS = (130, 290)  # the reused slot's prompt lengths, round by round


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_traced_decode_alternating_prefill(mesh_device):
    model, hf_model, cfg = _model(mesh_device)
    cols = mesh_device.shape[1]
    g = torch.Generator().manual_seed(11)
    steps = 2  # traced decode steps per round
    traced = SlotDecodeTrace(model)

    def sequence(length, decode_steps):
        return torch.randint(0, cfg.vocab_size, (length + decode_steps,), generator=g)

    # Users that stay: slot 18 starts at 505 tokens, so its decode reaches the next QSA width in the last rounds.
    base = {0: 300, 18: 505, 31: 200}
    seqs = {s: sequence(n, steps * ALTERNATING_ROUNDS) for s, n in base.items()}
    refs = {s: ref.run_causal_lm(hf_model, q[None])[0] for s, q in seqs.items()}
    pos = dict(base)
    out = model.prefill_slots({s: seqs[s][:n] for s, n in base.items()})
    for s, n in base.items():
        _check(out[s], refs[s][n - 1], f"slot {s} prefill {n}")

    history = []  # per round: (events after the round, widths captured in the round)
    for r in range(ALTERNATING_ROUNDS):
        n = ALTERNATING_LENGTHS[r % len(ALTERNATING_LENGTHS)]
        if r:
            model.slots.free(5)
        seqs[5] = sequence(n, steps)
        refs[5] = ref.run_causal_lm(hf_model, seqs[5][None])[0]
        out = model.prefill_slots({5: seqs[5][:n]})
        _check(out[5], refs[5][n - 1], f"round {r}: slot 5 reused, prefill {n}")
        pos[5] = n
        captured_before = len(traced.captured)
        for i in range(steps):
            tokens = torch.zeros(model.rows, cols, dtype=torch.long)
            active = torch.zeros(model.rows, cols, dtype=torch.bool)
            for s in pos:
                tokens[divmod(s, cols)] = seqs[s][pos[s]]
                active[divmod(s, cols)] = True
            logits = traced.decode(tokens, active)
            for s in pos:
                _check(logits[divmod(s, cols)], refs[s][pos[s]], f"round {r} step {i}: slot {s} at {pos[s]}")
                pos[s] += 1
        history.append((traced.events(), traced.captured[captured_before:]))
        print(f"round {r} (prefill {n}): {history[-1][0]}, captured widths {history[-1][1]}")

    try:
        assert len(set(traced.captured)) >= 2, f"captured widths {traced.captured}: the decode never changed width"
        # Once both prompt lengths have run (rounds 0 and 1), a prefill releases nothing, and a capture is only the
        # first one of a new width.
        for r in range(len(ALTERNATING_LENGTHS), ALTERNATING_ROUNDS):
            earlier = {w for _, ws in history[:r] for w in ws}
            again = [w for w in history[r][1] if w in earlier]
            assert not again, f"round {r}: width(s) {again} captured again (traces released in steady state)"
    finally:
        traced.release()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("decode_mode", ["eager", "traced"])
def test_qsa_store_of_inactive_and_completing_users(mesh_device, decode_mode):
    model, _, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    ratio = IndexerConfig.from_args(model.args).compress_ratio
    g = torch.Generator().manual_seed(13)
    # slot -> prompt length: the decode token sits at that position. 303 and 299 end a block ((p + 1) % 4 == 0),
    # 301 and 302 are in the middle of one.
    completes, middle, skips_middle, skips_completing = 0, 5, 18, 31
    lengths = {completes: 303, middle: 301, skips_middle: 302, skips_completing: 299}
    active_slots = (completes, middle)
    assert all((lengths[s] + 1) % ratio == 0 for s in (completes, skips_completing))
    assert all((lengths[s] + 1) % ratio != 0 for s in (middle, skips_middle))
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + 1,), generator=g) for s, n in lengths.items()}
    model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items()})
    attention = [layer.attention for layer in model.layers if not layer.is_linear]

    def qsa_state():
        """Per attention layer: (block cache [rows, cols, blocks, D], running block sum [rows, cols, 1, D])."""
        return [
            (per_device(mesh_device, a.indexer._block_cache), per_device(mesh_device, a.indexer._acc))
            for a in attention
        ]

    before = qsa_state()
    tokens = torch.zeros(rows, cols, dtype=torch.long)
    active = torch.zeros(rows, cols, dtype=torch.bool)
    for s in active_slots:
        tokens[divmod(s, cols)] = seqs[s][lengths[s]]
        active[divmod(s, cols)] = True
    traced = SlotDecodeTrace(model) if decode_mode == "traced" else None
    try:
        (model.decode_slots if traced is None else traced.decode)(tokens, active)
        after = qsa_state()
    finally:
        if traced is not None:
            traced.release()

    # The completed block as a prefill of the same tokens pools it, on a free chip.
    pooled_slot = 12
    model.prefill_slots({pooled_slot: seqs[completes][: lengths[completes] + 1]})
    pooled = qsa_state()

    block = lengths[completes] // ratio
    for i, ((cache0, acc0), (cache1, acc1), (cache_p, _)) in enumerate(zip(before, after, pooled)):
        at = lambda s: divmod(s, cols)  # noqa: E731
        for s in (skips_middle, skips_completing):
            assert torch.equal(
                cache1[at(s)], cache0[at(s)]
            ), f"layer {i}: slot {s} skipped the step, its blocks changed"
            assert torch.equal(acc1[at(s)], acc0[at(s)]), f"layer {i}: slot {s} skipped the step, its block sum changed"
        assert torch.equal(cache1[at(middle)], cache0[at(middle)]), f"layer {i}: slot {middle} completed no block"
        assert not torch.equal(acc1[at(middle)], acc0[at(middle)]), f"layer {i}: slot {middle}'s block sum did not move"
        changed = (cache1[at(completes)] != cache0[at(completes)]).any(dim=-1).nonzero().flatten().tolist()
        assert changed == [block], f"layer {i}: slot {completes} wrote block rows {changed}, expected [{block}]"
        _check(
            cache1[at(completes)][block],
            cache_p[at(pooled_slot)][block],
            f"layer {i}: decoded block {block} vs prefill",
        )


def _user_state(model, slot):
    """Host copies of one user's GDN state (recurrent state, conv windows, carries) and PLE conv history, on every chip
    of its mesh row: {name: tensor}. The row's users are batched: user c is index c of the state's user dim."""
    rows, cols = model.mesh.shape
    r, c = divmod(slot, cols)
    chips = range(r * cols, (r + 1) * cols)  # get_device_tensors lists the chips in mesh order

    def per_chip(t, index):
        return torch.stack([ttnn.to_torch(ttnn.get_device_tensors(t)[d])[index].float() for d in chips])

    out = {}
    for i, layer in enumerate(model.layers):
        att = layer.attention
        if layer.is_linear:
            out[f"layer {i} recurrent"] = per_chip(att._row_rec, (c,))
            for k, w in enumerate(att._row_conv):
                out[f"layer {i} conv {k}"] = per_chip(w, (slice(None), c))
            out[f"layer {i} carry"] = per_chip(att._carries[c], (slice(None),))
        if layer.ple is not None:
            out[f"layer {i} ple history"] = per_chip(layer.ple_history, (slice(None), c))
            out[f"layer {i} ngram context"] = torch.as_tensor(layer.ple_states[c].token_context[r]).clone()
    return out


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("decode_mode", ["eager", "traced"])
@pytest.mark.parametrize("gdn", ["unfused", "fused"])
def test_paused_users_keep_their_state(mesh_device, decode_mode, gdn):
    model, hf_model, cfg = _model(mesh_device)
    for layer in model.layers:
        if layer.is_linear:
            layer.attention.decode_fused = gdn == "fused"
    cols = mesh_device.shape[1]
    g = torch.Generator().manual_seed(17)
    steps = 3
    # Paused users in different rows and columns, next to active users of the same rows.
    lengths = {0: 300, 1: 150, 5: 130, 6: 200, 18: 384, 31: 200}
    paused = (1, 6, 31)
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + 2 * steps + 1,), generator=g) for s, n in lengths.items()}
    refs = {s: ref.run_causal_lm(hf_model, seqs[s][None])[0] for s in paused}
    model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items()})
    pos = dict(lengths)
    traced = SlotDecodeTrace(model) if decode_mode == "traced" else None
    decode_step = model.decode_slots if traced is None else traced.decode

    def decode(slots):
        tokens = torch.zeros(model.rows, cols, dtype=torch.long)
        active = torch.zeros(model.rows, cols, dtype=torch.bool)
        for s in slots:
            tokens[divmod(s, cols)] = seqs[s][pos[s]]
            active[divmod(s, cols)] = True
        logits = decode_step(tokens, active)
        for s in slots:
            pos[s] += 1
        return logits

    def check_paused(what):
        for s in paused:
            now = _user_state(model, s)
            changed = [k for k in kept[s] if not torch.equal(now[k], kept[s][k])]
            assert not changed, f"{gdn} {decode_mode} {what}: paused slot {s} changed {changed[:4]}"

    try:
        kept = {s: _user_state(model, s) for s in paused}
        for step in range(steps):
            decode([s for s in lengths if s not in paused])
            check_paused(f"step {step}")
        # Other users of the paused users' rows start while they wait: a new user next to slot 1 (row 0), slot 5 of
        # slot 6's row reused by a new user. Their prefills restart those users' state and write the rows' history.
        for s, n in ((2, 170), (5, 260)):
            if s in pos:
                model.slots.free(s)
            seqs[s] = torch.randint(0, cfg.vocab_size, (n + 2 * steps + 1,), generator=g)
            model.prefill_slots({s: seqs[s][:n]})
            pos[s] = n
            check_paused(f"prefill of slot {s}")
        for step in range(steps):
            decode([s for s in pos if s not in paused])
            check_paused(f"step {step} after the prefills")
        # Resumed, the paused users continue where they stopped.
        logits = decode(list(pos))
        for s in paused:
            _check(
                logits[divmod(s, cols)], refs[s][lengths[s]], f"{gdn} {decode_mode}: slot {s} resumed at {lengths[s]}"
            )
    finally:
        if traced is not None:
            traced.release()
