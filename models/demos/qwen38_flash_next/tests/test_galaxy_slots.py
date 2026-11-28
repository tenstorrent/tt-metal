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
from the same state, and a waiting user's KV rows and QSA blocks must not change; so must the replays of repeated
masks, whose position inputs were written while the device ran the step before.
test_write_ahead_replays_match_eager: every user decodes many traced steps back to back, each on position inputs
written while the device ran the step before, after the serving warm-up (every QSA width captured): at one QSA width
(same trace, same input tensors), and across a width change (the step before it writes into the wider trace). Each
step's logits must be bit for bit an eager decode's from the same start, and so must the state at the end; every step
after the first must use the inputs written ahead, and nothing is captured after the warm-up.

test_device_token_feedback_matches_host_tokens: free-running greedy traced decode of every user across a QSA width
change, with the device token feedback (each step's greedy ids merged on device and fed to the next step; the host
writes ids only on the first step) and without it (host merge, host-written ids): the same tokens every step and the
same state at the end.

test_device_token_feedback_across_slot_changes: the same comparison through what serving does between steps: four
slots replaced at once (one with the first id its lane's tensor already holds), users paused and resumed, sampled lanes
(the host's id is not the greedy one), new users joining idle slots, and a long user that moves the steps to a wider QSA
trace until it is replaced by a short one. Feedback on and off must give the same tokens on every active lane and the
same state at the end; a stale id in the shared tensor would change both.

test_paused_users_keep_their_state: users that skip several decode steps (eager or replayed, with the fused GDN
recurrence or without), while users of their rows decode, a new user is prefilled next to them and a slot of their row
is reused, keep their GDN recurrent state, conv windows and carries, their PLE conv history and their n-gram context bit
for bit, and decode correctly (against HF) when they resume.

test_qsa_store_of_inactive_and_completing_users: one decode step (eager or a traced replay) with users that complete a
QSA block, users in the middle of one and live users that skip the step (one of them would complete a block). Only the
completing users' block row may change, matching the block a prefill of the same tokens pools, and the skipped users'
block cache and running block sum must not change.

test_traced_decode_alternating_prefill: the serving startup (every prefill variant, then the trace of every QSA width),
then rounds of a slot reused by a new user, cycling three prompt lengths, each followed by traced decode steps of every
user (checked against HF), while another user's decode crosses into the next QSA width. After startup nothing is
captured or released: neither the new prompt lengths nor the wider width.
test_sparse_prefill_slots: the same stack with 256-token prefill passes, so a mesh row's pass of 4 x 256 tokens takes
the sparse prefill MoE (tt/sparse_moe.py) and the last, shorter pass the dense one. After the serving startup, prefill
logits and traced decode must match HF, and a slot reused by new prompts whose prefill runs the sparse experts must
neither compile a program (ensure_warm) nor capture or release a trace.

test_packed_decode_inputs_unpack_exactly: the decode step's inputs, uploaded packed in one write and unpacked on device
(Qwen38FlashNextModel.decode_inputs / _unpack_decode), PLE n-gram embeddings included, are bit for bit the tensors the
per-input uploads made (same shape, dtype and layout on every chip) at positions around every QSA boundary, with some
users skipping the step.
Hardware only (sparse_sdpa).
"""

import hashlib
import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device
from models.demos.qwen38_flash_next.tt.model import (
    PREFILL_CHUNK,
    Qwen38FlashNextModel,
    _free_prefill_caches,
    serving_passes,
)
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.slots import (
    DecodeKeep,
    SlotDecodeInputs,
    per_chip,
    per_chip_local,
    per_chip_positions,
)
from models.demos.qwen38_flash_next.tt.sparse_moe import SPARSE_MIN_TOKENS_PER_ROW, SparseRoutedExperts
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


def _model(mesh_device, prefill_chunk=PREFILL_CHUNK, max_seq_len=MAX_SEQ_LEN, multicore_router=None):
    """The bounded random-weight stack, one user per chip, and its HF reference -> (model, hf_model, cfg).
    multicore_router: the MoE router of every layer (None: the run configuration's)."""
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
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
        prefill_chunk=prefill_chunk,
        slot_users=True,
        multicore_router=multicore_router,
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
    traced = None
    if decode_mode == "traced":  # every prefill variant before the traces, then every width on the first step
        model.warm_up_prefill()
        traced = SlotDecodeTrace(model)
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
        assert len(traced.replays) >= 2, f"replayed widths {traced.replays}: the decode never changed width"
        assert traced.events() == {"captures": len(model.decode_widths()), "releases": 0}, traced.events()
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

    # Replays with different active masks: every user, then subsets with the others waiting a step, then every user
    # three times (the last two on position inputs written while the device ran the step before, SlotDecodeTrace).
    masks = [list(lengths), [0, 18], [5, 9, 31], list(lengths), list(lengths), list(lengths)]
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
        assert traced.ahead_hits == 2, f"{traced.ahead_hits} steps used the position inputs written ahead, expected 2"
        last = traced.step_times[-1]  # written ahead: only the token inputs before the replay
        # (+ the token ids with the device token feedback: the step before read its logits, not its greedy ids)
        token_writes = 1 + int(model.device_token_feedback)
        assert last["ahead_hit"] and last["writes"] == token_writes, f"writes of a step written ahead: {last}"
    finally:
        traced.release()


# A serving session from a clean state: users of mixed lengths below 512 tokens (QSA width 128; slot 0 is the user
# _warm_qsa_pass writes; slot 18 crosses into width 256 at position 516), then new users mid-decode (1000 runs the QSA
# sparse chunks of every start).
SESSION_USERS = {0: 450, 5: 130, 18: 508, 31: 37}
SESSION_LATE_USER = {9: 290, 12: 1000}
SESSION_STEPS = (12, 4)  # decode steps before and after the late users


def _session_state(model, slots):
    """The state of these users that the session writes in full: GDN state and PLE history (_user_state), n-gram
    context, QSA block sum, position: {name: tensor}. KV rows and QSA blocks past each user's position are never read
    and are left out; the logits cover the ones that are."""
    out = {}
    for s in slots:
        out.update({f"slot {s} {k}": v for k, v in _user_state(model, s).items()})
        out[f"slot {s} position"] = model.slots.position[divmod(s, model.cols)].clone()
    for i, layer in enumerate(model.layers):
        if not layer.is_linear:  # one block sum per chip, in mesh order: slot s is chip s
            chips = ttnn.get_device_tensors(layer.attention.indexer._acc)
            out.update({f"slot {s} layer {i} qsa block sum": ttnn.to_torch(chips[s]).float() for s in slots})
    return out


def _save_state(model):
    """Device copies of the device state and a host copy of the host state, for _restore_state."""
    device = _device_state(model)
    return {k: ttnn.clone(t) for k, t in device.items()}, _host_state(model)


def _restore_state(model, saved):
    """Put back (and free) a _save_state."""
    copies, host = saved
    for k, t in _device_state(model).items():
        ttnn.copy(copies[k], t)
        ttnn.deallocate(copies[k])
    model.slots.position.copy_(host["slot positions"])
    for i, layer in enumerate(model.layers):
        if layer.ple is not None:
            for u, st in enumerate(layer.ple_states):
                st.token_context = host[f"layer {i} ngram context {u}"].clone()


WRITE_AHEAD_STEPS = 64


def _logits_digest(logits):
    return hashlib.sha256(logits.contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("span, first, widths_crossed", [("one_width", 140, 1), ("width_change", 200, 2)])
def test_write_ahead_replays_match_eager(mesh_device, span, first, widths_crossed):
    model, _, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(11)
    users = rows * cols
    lengths = {s: first + (7 * s) % 40 for s in range(users)}
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + WRITE_AHEAD_STEPS,), generator=g) for s, n in lengths.items()}
    model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items()})
    active = torch.ones(rows, cols, dtype=torch.bool)
    start = model.slots.position.clone()
    widths = {model.decode_width(active, start + k) for k in range(WRITE_AHEAD_STEPS + 1)}
    assert len(widths) == widths_crossed, f"{span}: the steps take QSA widths {sorted(widths)}: pick other lengths"

    def tokens_at(k):
        tokens = torch.zeros(rows, cols, dtype=torch.long)
        for s, n in lengths.items():
            tokens[divmod(s, cols)] = seqs[s][n + k]
        return tokens

    # Eager: the reference of every step (as digests of the exact logits), then back to the start.
    saved = _save_state(model)
    eager = [_logits_digest(model.decode_slots(tokens_at(k), active)) for k in range(WRITE_AHEAD_STEPS)]
    eager_end = _snapshot(model)
    _restore_state(model, saved)
    assert torch.equal(model.slots.position, start)

    traced = SlotDecodeTrace(model)
    try:
        traced.warm_up()  # the serving startup: every QSA width up to max_seq_len
        captured = list(traced.captured)
        assert widths <= set(captured), f"warm-up captured {captured}, the steps take {sorted(widths)}"
        for k in range(WRITE_AHEAD_STEPS):
            replayed = traced.decode(tokens_at(k), active)
            assert _logits_digest(replayed) == eager[k], f"step {k}: replay logits differ from eager"
        summary = traced.split_summary()
        print(f"{span}: widths {sorted(widths)}, {summary}")
        hits = traced.ahead_hits
        assert hits == WRITE_AHEAD_STEPS - 1, f"{hits} of {WRITE_AHEAD_STEPS - 1} steps used inputs written ahead"
        assert traced.captured == captured, f"captured after the warm-up: {traced.captured[len(captured):]}"
        steady = list(traced.step_times)[1:]
        # The token inputs (+ the token ids with the device token feedback: the teacher-forced tokens are not the
        # device's greedy ids) and the next step's positions.
        token_writes = 1 + int(model.device_token_feedback)
        steady_writes = {(t["writes"], t["ahead_writes"]) for t in steady}
        assert steady_writes == {(token_writes, 1)}, f"a steady step wrote more than its inputs: {steady_writes}"
        _assert_same(_snapshot(model), eager_end, f"after {WRITE_AHEAD_STEPS} traced steps")
    finally:
        traced.release()


def _set_device_token_feedback(model, on):
    """Switch a built model's device token feedback (run_config fixes it per model): its token pack is rebuilt and its
    decode program variants count as new (the switch picks other decode ops). No decode trace may exist."""
    assert model.decode_trace is None or not model.decode_trace.traces, "release the decode traces first"
    model.device_token_feedback = on
    model._token_pack = None
    model._warm_shapes = {k for k in model._warm_shapes if k[0] != "decode"}


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_device_token_feedback_matches_host_tokens(mesh_device):
    model, _, cfg = _model(mesh_device)
    assert model.device_token_feedback, "on by default (run_config QWEN38_DEVICE_TOKEN_FEEDBACK)"
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(17)
    users = rows * cols
    lengths = {s: 200 + (7 * s) % 40 for s in range(users)}  # as test_write_ahead_replays_match_eager's width change
    model.prefill_slots({s: torch.randint(0, cfg.vocab_size, (n,), generator=g) for s, n in lengths.items()})
    active = torch.ones(rows, cols, dtype=torch.bool)
    start = model.slots.position.clone()
    widths = {model.decode_width(active, start + k) for k in range(WRITE_AHEAD_STEPS + 1)}
    assert len(widths) == 2, f"the steps take QSA widths {sorted(widths)}: pick other lengths"
    first = torch.randint(0, cfg.vocab_size, (rows, cols), generator=g)

    def run(feedback):
        _set_device_token_feedback(model, feedback)
        traced = SlotDecodeTrace(model)
        try:
            traced.warm_up()
            tokens, out = first, []
            for _ in range(WRITE_AHEAD_STEPS):
                tokens = traced.decode(tokens, active, greedy=True)
                out.append(tokens)
            summary = traced.split_summary()
            print(f"device_token_feedback={feedback}: widths {sorted(widths)}, {summary}")
            return torch.stack(out), summary, _snapshot(model)
        finally:
            traced.release()

    saved = _save_state(model)
    on_tokens, on_summary, on_state = run(True)
    _restore_state(model, saved)
    assert torch.equal(model.slots.position, start)
    off_tokens, off_summary, off_state = run(False)
    differ = (on_tokens != off_tokens).nonzero().tolist()
    assert not differ, f"{len(differ)} tokens differ (step, row, col), e.g. {differ[:5]}"
    _assert_same(on_state, off_state, "after the greedy steps, feedback on vs off")
    assert on_summary["ids_write_rate"] == 1 / WRITE_AHEAD_STEPS, "with the feedback only the first step writes ids"
    assert off_summary["ids_write_rate"] == 0


FEEDBACK_PHASE_STEPS = 5  # traced decode steps between two of the schedule's slot changes


def _first_width_change(model, slot, start=300):
    """The smallest prompt length >= start whose decode, with slot alone setting the width (the others shorter),
    changes QSA width within FEEDBACK_PHASE_STEPS steps."""
    active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
    active[divmod(slot, model.cols)] = True
    for n in range(start, model.args.max_seq_len - 4 * FEEDBACK_PHASE_STEPS):
        positions = torch.zeros(model.rows, model.cols, dtype=torch.long)
        positions[divmod(slot, model.cols)] = n
        if model.decode_width(active, positions) != model.decode_width(active, positions + FEEDBACK_PHASE_STEPS - 1):
            return n
    raise AssertionError("no QSA width change below max_seq_len")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_device_token_feedback_across_slot_changes(mesh_device):
    """Greedy traced decode through a serving schedule, device token feedback on and off (module docstring): the
    tokens of every active lane at every step and the state at the end must be equal."""
    model, _, cfg = _model(mesh_device)
    assert model.device_token_feedback, "on by default (run_config QWEN38_DEVICE_TOKEN_FEEDBACK)"
    rows, cols = mesh_device.shape
    users = rows * cols
    g = torch.Generator().manual_seed(23)
    model.warm_up_prefill()  # every prefill variant before any decode trace (prefills run between the steps)
    long_slot, idle = 18, (30, 31)  # the long user; slots without a user until the last phase
    long_len = _first_width_change(model, long_slot)
    lengths = {s: 120 + (11 * s) % 90 for s in range(users) if s not in idle}
    lengths[long_slot] = long_len
    prompts = {s: torch.randint(0, cfg.vocab_size, (n,), generator=g) for s, n in lengths.items()}
    # The schedule's new requests: (phase, {slot: prompt}); slot 18's replacement is short (the width goes back).
    replaced = {
        s: torch.randint(0, cfg.vocab_size, (n,), generator=g) for s, n in {2: 150, 13: 260, 18: 110, 27: 200}.items()
    }
    joining = {s: torch.randint(0, cfg.vocab_size, (n,), generator=g) for s, n in {30: 140, 31: 230}.items()}
    paused = (5, 6, 20)
    sampled = (9, 22)
    coincident = 13  # its new request's first id: the id its lane's tensor holds (no host write for that lane)
    logits = model.prefill_slots(prompts)
    first = torch.zeros(rows, cols, dtype=torch.long)
    for s, out in logits.items():
        first[divmod(s, cols)] = int(out.argmax())
    start_active = torch.ones(rows, cols, dtype=torch.bool)
    for s in idle:
        start_active[divmod(s, cols)] = False
    saved = _save_state(model)
    start_positions = model.slots.position.clone()

    def lane(s):
        return divmod(s, cols)

    def run(feedback):
        _set_device_token_feedback(model, feedback)
        traced = SlotDecodeTrace(model)
        out, widths = [], []
        try:
            traced.warm_up()
            tokens, active = first.clone(), start_active.clone()

            def steps(what, forced=None):
                nonlocal tokens
                for i in range(FEEDBACK_PHASE_STEPS):
                    if forced and i % 2:  # sampled lanes: the host's ids, not the greedy ones, every other step
                        for s, t in forced.items():
                            tokens[lane(s)] = t
                    widths.append(model.decode_width(active))
                    nxt = traced.decode(tokens, active, greedy=True)
                    out.append(torch.where(active, nxt, -1))
                    tokens = torch.where(active, nxt, tokens)
                print(f"feedback {feedback}, {what}: widths {widths[-FEEDBACK_PHASE_STEPS:]}, {traced.split_summary()}")

            steps("start (the long user crosses a width)")
            # Four slots replaced at once, between two steps.
            held = tokens.clone()
            for s in replaced:
                model.slots.free(s)
            new = model.prefill_slots(replaced)
            for s, o in new.items():
                tokens[lane(s)] = held[lane(s)] if s == coincident else int(o.argmax())
            steps("after four replacements (the long user replaced by a short one)")
            resume = {s: tokens[lane(s)].clone() for s in paused}
            for s in paused:
                active[lane(s)] = False
                tokens[lane(s)] = 0  # an idle lane's id is anything
            steps("paused users", forced={s: (97 * s) % cfg.vocab_size for s in sampled})
            for s in paused:
                active[lane(s)] = True
                tokens[lane(s)] = resume[s]
            steps("paused users resumed")
            new = model.prefill_slots(joining)
            for s, o in new.items():
                active[lane(s)] = True
                tokens[lane(s)] = int(o.argmax())
            steps("new users in idle slots", forced={s: (89 * s) % cfg.vocab_size for s in sampled})
            return torch.stack(out), widths, traced.split_summary(), _snapshot(model)
        finally:
            traced.release()

    on_tokens, on_widths, on_summary, on_state = run(True)
    _restore_state(model, saved)
    model.slots.live.copy_(saved[1]["slots live"])  # the idle slots are free again for the second run's joins
    assert torch.equal(model.slots.position, start_positions)
    off_tokens, off_widths, off_summary, off_state = run(False)
    assert on_widths == off_widths
    assert len(set(on_widths)) >= 2 and on_widths[-1] != max(on_widths), f"QSA widths {on_widths}: up and back"
    differ = (on_tokens != off_tokens).nonzero().tolist()
    assert not differ, f"{len(differ)} tokens differ (step, row, col), e.g. {differ[:5]}"
    _assert_same(on_state, off_state, "after the schedule, feedback on vs off")
    assert 0 < on_summary["ids_write_rate"] < 1, f"feedback on: the host wrote ids on some steps only: {on_summary}"
    assert off_summary["ids_write_rate"] == 0


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_startup_warm_up_does_not_change_results(mesh_device):
    """The startup warm-up (Qwen38FlashNextModel.warm_up_prefill with its _warm_qsa_pass at synthetic positions, and
    the capture of every decode trace) leaves no observable trace: the same serving session gives bit-identical
    prefill and decode logits, and the same per-user state (KV, QSA indexer, GDN, PLE, n-gram), on a clean model in
    eager decode and after the warm-up in traced decode."""
    model, _, cfg = _model(mesh_device)
    cols = mesh_device.shape[1]
    g = torch.Generator().manual_seed(29)
    users = {**SESSION_USERS, **SESSION_LATE_USER}
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + sum(SESSION_STEPS),), generator=g) for s, n in users.items()}

    def session(decode):
        model.slots.live[:] = False
        pos, out = {}, []

        def prefill(lengths):
            logits = model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items()})
            out.extend((f"slot {s} prefill {n}", logits[s]) for s, n in lengths.items())
            pos.update(lengths)

        def steps(n):
            for _ in range(n):
                tokens = torch.zeros(model.rows, cols, dtype=torch.long)
                active = torch.zeros(model.rows, cols, dtype=torch.bool)
                for s in pos:
                    tokens[divmod(s, cols)] = seqs[s][pos[s]]
                    active[divmod(s, cols)] = True
                logits = decode(tokens, active)
                out.extend((f"slot {s} decode at {pos[s]}", logits[divmod(s, cols)]) for s in pos)
                for s in pos:
                    pos[s] += 1

        prefill(SESSION_USERS)
        steps(SESSION_STEPS[0])
        prefill(SESSION_LATE_USER)
        steps(SESSION_STEPS[1])
        return out, _session_state(model, sorted(users))

    clean, clean_state = session(model.decode_slots)  # nothing has run on this model before
    model.slots.live[:] = False  # the session ends: the warm-up runs before any user, as at a server's startup

    print(f"warm-up: prefill {model.warm_up_prefill()}")
    # At this max_seq_len the per-user warm prefills already run every QSA chunk shape, so warm_up_prefill needs no
    # _warm_qsa_pass; run it here at every pass a prompt can take, so its writes at synthetic positions are in the state.
    attention = [layer.attention for layer in model.layers if not layer.is_linear]
    for start, n in serving_passes(model.prefill_chunk, model.args.max_seq_len):
        try:
            model._warm_qsa_pass(start, n)
        finally:
            _free_prefill_caches(attention)
    model.slots.live[:] = False
    traced = SlotDecodeTrace(model)
    try:
        print(f"warm-up: decode traces {traced.warm_up()}")
        startup = traced.events()
        warmed, warmed_state = session(traced.decode)
        assert traced.events() == startup, f"captured while serving: {traced.events()} after startup {startup}"
        assert len(traced.replays) >= 2, f"replayed widths {traced.replays}: the decode never changed width"
    finally:
        traced.release()

    assert [k for k, _ in warmed] == [k for k, _ in clean]
    differ = [k for (k, a), (_, b) in zip(warmed, clean) if not torch.equal(a, b)]
    assert not differ, f"{len(differ)} of {len(clean)} logits differ after the warm-up, e.g. {differ[:5]}"
    _assert_same(warmed_state, clean_state, "user state after the session")


ALTERNATING_ROUNDS = 6
ALTERNATING_LENGTHS = (130, 290, 650)  # the reused slot's prompt lengths, round by round (650: three QSA chunk shapes)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_traced_decode_alternating_prefill(mesh_device):
    model, hf_model, cfg = _model(mesh_device)
    cols = mesh_device.shape[1]
    g = torch.Generator().manual_seed(11)
    steps = 2  # traced decode steps per round
    # Startup: every prefill variant, then the trace of every QSA width.
    warm = model.warm_up_prefill()
    traced = SlotDecodeTrace(model)
    report = traced.warm_up()
    widths = model.decode_widths()
    print(f"warm-up: prefill {warm}, decode traces {report}")
    assert report["widths"] == widths and len(widths) >= 2, (report, widths)
    assert all(b > 0 for b in traced.trace_bytes.values()), traced.trace_bytes
    startup = traced.events()
    assert startup == {"captures": len(widths), "releases": 0}, startup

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

    for r in range(ALTERNATING_ROUNDS):
        n = ALTERNATING_LENGTHS[r % len(ALTERNATING_LENGTHS)]
        if r:
            model.slots.free(5)
        seqs[5] = sequence(n, steps)
        refs[5] = ref.run_causal_lm(hf_model, seqs[5][None])[0]
        out = model.prefill_slots({5: seqs[5][:n]})  # a new user in the middle of the others' decode
        _check(out[5], refs[5][n - 1], f"round {r}: slot 5 reused, prefill {n}")
        pos[5] = n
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
        print(f"round {r} (prefill {n}): {traced.events()}, replays per width {traced.replays}")
        assert traced.events() == startup, f"round {r}: {traced.events()} after startup {startup}"

    try:
        assert len(traced.replays) >= 2, f"replayed widths {traced.replays}: the decode never changed width"
    finally:
        traced.release()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_serving_compiles_nothing_after_startup(mesh_device):
    """Independent of the warm keys (Qwen38FlashNextModel.serving_prefill_keys, ensure_warm): after the startup
    warm-up and the capture of every decode trace, the device's own program cache count must not change through a
    serving mix: prompts of mixed lengths prefilled together, partially active rows and columns, a decode that crosses
    QSA widths, slots freed and reused by new users mid-decode, and multi-pass prompts. Every output is checked
    against HF, so the run is a real one."""
    model, hf_model, cfg = _model(mesh_device)
    cols = mesh_device.shape[1]
    g = torch.Generator().manual_seed(23)

    print(f"warm-up: prefill {model.warm_up_prefill()}")
    traced = SlotDecodeTrace(model)
    print(f"warm-up: decode traces {traced.warm_up()}")
    startup = traced.events()
    programs = mesh_device.num_program_cache_entries()
    print(f"program cache after startup: {programs} entries")

    seqs, refs, pos = {}, {}, {}

    def new_users(lengths, decode_steps):
        for s, n in lengths.items():
            seqs[s] = torch.randint(0, cfg.vocab_size, (n + decode_steps,), generator=g)
            refs[s] = ref.run_causal_lm(hf_model, seqs[s][None])[0]
        out = model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items()})
        for s, n in lengths.items():
            _check(out[s], refs[s][n - 1], f"slot {s} prefill {n}")
            pos[s] = n

    def decode(users, steps):
        for _ in range(steps):
            tokens = torch.zeros(model.rows, cols, dtype=torch.long)
            active = torch.zeros(model.rows, cols, dtype=torch.bool)
            for s in users:
                tokens[divmod(s, cols)] = seqs[s][pos[s]]
                active[divmod(s, cols)] = True
            logits = traced.decode(tokens, active)
            for s in users:
                _check(logits[divmod(s, cols)], refs[s][pos[s]], f"slot {s} decode at {pos[s]}")
                pos[s] += 1

    def no_new_programs(what):
        now = mesh_device.num_program_cache_entries()
        print(f"{what}: {now} programs, {traced.events()}, replays per width {traced.replays}")
        assert now == programs, f"{what}: {now - programs} program(s) compiled after startup"
        assert traced.events() == startup, f"{what}: {traced.events()} after startup {startup}"

    # Mixed lengths together, a few users on a few rows and columns (1, 2 and 4 passes of 128; 130 and 290 end inside
    # a pass); slot 18 at 505 crosses into the next QSA width during the decode below.
    new_users({0: 37, 9: 130, 18: 505, 27: 290}, decode_steps=40)
    no_new_programs("mixed-length prefill")
    decode([0, 9, 18, 27], steps=8)
    decode([9, 27], steps=4)  # half of the users paused
    no_new_programs("partially active decode")
    # Slots freed and reused mid-decode, a whole row of new users and a multi-pass prompt beside the running ones.
    model.slots.free(9)
    model.slots.free(0)
    new_users({9: 700, 0: 64, 1: 200, 2: 129, 3: 1000}, decode_steps=12)
    no_new_programs("slot reuse and new users mid-decode")
    decode([0, 1, 2, 3, 9, 18, 27], steps=6)
    decode([3, 18], steps=6)
    no_new_programs("decode after reuse")
    # A single new user while everyone else waits, in a slot that was never used.
    new_users({31: 513}, decode_steps=4)
    decode([31, 18], steps=4)
    no_new_programs("single late user")

    try:
        assert len(traced.replays) >= 2, f"replayed widths {traced.replays}: the decode never changed width"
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
            out[f"layer {i} carry"] = per_chip(att._row_carry, (c,))
        if layer.ple is not None:
            out[f"layer {i} ple history"] = per_chip(layer.ple_history, (c,))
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
    if decode_mode == "traced":  # the prefills between replays must not compile anything
        model.warm_up_prefill()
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


SPARSE_PREFILL_CHUNK = 2 * PREFILL_CHUNK  # a pass of 4 users x 256 tokens is 1024 tokens per row: the sparse minimum
SPARSE_ROUNDS = 4  # slot 5 reused with the same prompt length, 300 tokens


def _chip_bits(t):
    """Every chip's copy of t as int bits (exact compare of uint32, int32, fp32 and bf16), in mesh order."""
    out = []
    for d in ttnn.get_device_tensors(t):
        x = ttnn.to_torch(d)
        out.append(x.view(torch.int16) if x.dtype == torch.bfloat16 else x.view(torch.int32))
    return out


def _assert_bits_equal(actual, expected, what):
    assert tuple(actual.shape) == tuple(expected.shape), f"{what}: shape {actual.shape} vs {expected.shape}"
    assert actual.dtype == expected.dtype, f"{what}: dtype {actual.dtype} vs {expected.dtype}"
    assert actual.layout == expected.layout, f"{what}: layout {actual.layout} vs {expected.layout}"
    for d, (a, e) in enumerate(zip(_chip_bits(actual), _chip_bits(expected))):
        assert torch.equal(a, e), f"{what}: chip {d} differs"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_sparse_prefill_slots(mesh_device, monkeypatch):
    model, hf_model, cfg = _model(mesh_device, prefill_chunk=SPARSE_PREFILL_CHUNK)
    cols = mesh_device.shape[1]
    assert model.args.moe_sparse_prefill, "the sparse prefill MoE is off (QWEN38_SPARSE_PREFILL=0?)"
    assert cols * SPARSE_PREFILL_CHUNK >= SPARSE_MIN_TOKENS_PER_ROW, "a full pass must reach the sparse minimum"

    # The serving startup: every prefill variant, then the trace of every QSA width; nothing is captured or released
    # after it.
    print(f"warm-up: prefill {model.warm_up_prefill()}")
    traced = SlotDecodeTrace(model)
    print(f"warm-up: decode traces {traced.warm_up()}")
    startup = traced.events()

    sparse_rows = []  # tokens per row of every sparse routed-expert call after the warm-up
    routed_partial = SparseRoutedExperts.routed_partial

    def counting(self, x, *a, **kw):
        sparse_rows.append(x.shape[-2])
        return routed_partial(self, x, *a, **kw)

    monkeypatch.setattr(SparseRoutedExperts, "routed_partial", counting)

    g = torch.Generator().manual_seed(17)
    steps = 2  # traced decode steps per round

    def sequence(length, decode_steps):
        return torch.randint(0, cfg.vocab_size, (length + decode_steps,), generator=g)

    def decode(pos, seqs, refs, what):
        for i in range(steps):
            tokens = torch.zeros(model.rows, cols, dtype=torch.long)
            active = torch.zeros(model.rows, cols, dtype=torch.bool)
            for s in pos:
                tokens[divmod(s, cols)] = seqs[s][pos[s]]
                active[divmod(s, cols)] = True
            logits = traced.decode(tokens, active)
            for s in pos:
                _check(logits[divmod(s, cols)], refs[s][pos[s]], f"{what} step {i}: slot {s} at {pos[s]}")
                pos[s] += 1

    # Passes (0, 256) and (256, 256) are sparse (1024 tokens per row), (512, 128) is dense (512 tokens per row).
    base = {0: 600, 18: 300, 31: 260}
    seqs = {s: sequence(n, steps * (SPARSE_ROUNDS + 1)) for s, n in base.items()}
    refs = {s: ref.run_causal_lm(hf_model, q[None])[0] for s, q in seqs.items()}
    out = model.prefill_slots({s: seqs[s][:n] for s, n in base.items()})
    for s, n in base.items():
        _check(out[s], refs[s][n - 1], f"slot {s} prefill {n} (sparse passes)")
    assert sparse_rows, "no prefill pass took the sparse experts"
    assert set(sparse_rows) == {cols * SPARSE_PREFILL_CHUNK}, f"sparse calls of {sorted(set(sparse_rows))} tokens"
    pos = dict(base)
    decode(pos, seqs, refs, "decode after the sparse prefill")

    try:
        for r in range(SPARSE_ROUNDS):
            if r:
                model.slots.free(5)
            seqs[5] = sequence(300, steps)
            refs[5] = ref.run_causal_lm(hf_model, seqs[5][None])[0]
            calls = len(sparse_rows)
            # ensure_warm: a program variant the warm-up missed fails the prefill (the decode traces are live)
            out = model.prefill_slots({5: seqs[5][:300]})
            _check(out[5], refs[5][299], f"round {r}: slot 5 reused, prefill 300")
            assert len(sparse_rows) > calls, f"round {r}: the prefill did not take the sparse experts"
            pos[5] = 300
            decode(pos, seqs, refs, f"round {r}")
            print(f"round {r}: {traced.events()}")
            assert traced.events() == startup, f"round {r}: {traced.events()} after startup {startup}"
    finally:
        traced.release()


@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_packed_decode_inputs_unpack_exactly(mesh_device, monkeypatch):
    model, _, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    indexer = model._indexer()
    c = indexer.cfg
    edges = [0, 1, 2, 3, 4, 5, 127, c.dense_rows - 1, c.dense_rows, c.dense_rows + 1, c.budget + 3, c.budget + 4]
    edges += [300, 511, 512, 513, 640, 767, 800, 1000, MAX_SEQ_LEN - 2, MAX_SEQ_LEN - 1]
    positions = torch.tensor((edges * (rows * cols // len(edges) + 1))[: rows * cols]).reshape(rows, cols)
    table = model.slots
    table.start(range(rows * cols))
    table.position[:] = positions
    active = torch.rand(rows, cols, generator=torch.Generator().manual_seed(5)) < 0.75
    active[0, 0], active[0, 1] = True, False
    tokens = torch.randint(0, cfg.vocab_size, (rows, cols), generator=torch.Generator().manual_seed(6))

    ple_layers = [layer for layer in model.layers if layer.ple is not None]
    assert ple_layers, "the stack has no PLE layer"
    contexts = {layer.layer_idx: [st.token_context.clone() for st in layer.ple_states] for layer in ple_layers}
    inputs = model.decode_inputs(tokens, active)
    # One write of the position inputs (written ahead in a traced decode) and one of the token inputs.
    assert inputs.writes == 2, f"{inputs.writes} host-to-device writes for one decode step"
    # The token ids in their own tensor with the device token feedback (one more write), else in the token inputs.
    assert inputs.token_ids.writes == int(model.device_token_feedback)
    owned = []
    try:
        clones, reshapes = [], []
        clone, reshape = ttnn.clone, ttnn.reshape

        def counting_reshape(t, *a, **kw):
            out = reshape(t, *a, **kw)
            reshapes.append(out.buffer_address() == t.buffer_address())
            return out

        monkeypatch.setattr(ttnn, "clone", lambda *a, **kw: clones.append(1) or clone(*a, **kw))
        monkeypatch.setattr(ttnn, "reshape", counting_reshape)
        ids, kv_rows, cos, sin, qsa, keep, ngram = model._unpack_decode(inputs, owned)
        monkeypatch.undo()
        print(f"unpack: {len(reshapes)} reshapes, {sum(reshapes)} views (no copy), {len(owned)} tensors owned")
        assert not clones, f"the unpacking cloned {len(clones)} tensors"
        # The per-input uploads decode_inputs made before the packing.
        ref = {"ids": model._token_ids(tokens)}
        for layer in ple_layers:  # the n-gram upload from the same contexts, which it advances the same way
            advanced = [st.token_context.clone() for st in layer.ple_states]
            for st, ctx in zip(layer.ple_states, contexts[layer.layer_idx]):
                st.token_context.copy_(ctx)
            ref[f"ngram.{layer.layer_idx}"] = layer.decode_ngram(tokens, active)
            for st, ctx in zip(layer.ple_states, advanced):
                assert torch.equal(st.token_context, ctx), f"layer {layer.layer_idx}: n-gram contexts differ"
        ref["rows"] = per_chip_positions(mesh_device, table.decode_positions(active))
        cos_h, sin_h = model.args.rope_tables.host(torch.where(active, positions, 0).flatten())
        shape = (rows, cols, 1, cos_h.shape[-1])
        ref["cos"] = per_chip(mesh_device, cos_h.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ref["sin"] = per_chip(mesh_device, sin_h.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        for name, (values, dtype) in DecodeKeep.host(active).items():
            ref[f"keep.{name}"] = per_chip_local(mesh_device, values, dtype)
        ref_qsa = indexer.decode_inputs(positions, active, width=inputs.width)
        got = {"ids": ids, "rows": kv_rows, "cos": cos, "sin": sin}
        got.update({f"ngram.{idx}": t for idx, t in ngram.items()})
        got.update({f"keep.{name}": getattr(keep, name) for name in DecodeKeep.NAMES})
        assert set(qsa.tensors) == set(ref_qsa.tensors)
        assert qsa.width == ref_qsa.width
        for name in ref_qsa.tensors:
            got[f"qsa.{name}"] = qsa.tensors[name]
            ref[f"qsa.{name}"] = ref_qsa.tensors[name]
        for name, expected in ref.items():
            actual = got[name]
            if name == "qsa.store_index":  # decode_static reshapes it to (1,): only its rank may differ
                assert actual.dtype == expected.dtype, name
                for d, (a, e) in enumerate(zip(_chip_bits(actual), _chip_bits(expected))):
                    assert torch.equal(a.flatten(), e.flatten()), f"{name}: chip {d} differs"
                continue
            _assert_bits_equal(actual, expected, name)
        ref_qsa.free()
        for name in ref:
            if not name.startswith("qsa."):
                ttnn.deallocate(ref[name])
    finally:
        for t in owned:
            ttnn.deallocate(t)
        inputs.free()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_slot_prefill_cache_replay(mesh_device, monkeypatch):
    """Verify startup trace capture and cache-hit replay for 128-token prefill."""

    model, hf_model, cfg = _model(mesh_device)
    model.slot_prefill_cache_enabled = True
    generator = torch.Generator().manual_seed(64)

    try:
        model.warm_up_prefill()

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        entries = dict(cache.entries)
        assert entries
        assert all(e.ready for e in entries.values())

        matches = [e for sig, e in entries.items() if sig.length == 128]
        assert len(matches) == 1
        entry = matches[0]

        trace_id = entry.controller.trace.trace_id
        assert trace_id is not None

        for request in range(3):
            tokens = torch.randint(0, cfg.vocab_size, (128,), generator=generator)
            expected = ref.run_causal_lm(hf_model, tokens[None])[0, -1]

            from unittest.mock import patch

            with patch.object(entry.controller, "replay", wraps=entry.controller.replay) as replay:
                actual = model.prefill_slots({0: tokens}, start=0, save_at={0: {}})[0]
                replay.assert_called_once()

            assert cache.entries == entries
            assert cache.get(entry.signature) is entry
            assert entry.ready
            assert entry.controller.trace.trace_id == trace_id

            _check(actual, expected, f"cache request {request}")
            model.slots.free(0)

    finally:
        model.release_slot_prefill_trace_cache()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_cached_prefill_decode_parity(mesh_device, monkeypatch):
    """Compare eager prefill, cached capture, cache hits and traced decode."""
    model, _, cfg = _model(mesh_device)
    generator = torch.Generator().manual_seed(6401)

    prompt = torch.randint(0, cfg.vocab_size, (128,), generator=generator)
    decode_ids = torch.randint(0, cfg.vocab_size, (8,), generator=generator).tolist()

    slot = 0
    r, c = model.slots.chip(slot)

    active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
    active[r, c] = True

    def run(cache_enabled, traced):
        model.slot_prefill_cache_enabled = cache_enabled

        trace = None
        try:
            logits = model.prefill_slots({slot: prompt})[slot]
            outputs = [logits.detach().cpu().clone()]

            if traced:
                trace = SlotDecodeTrace(model)

            tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)

            for step, token in enumerate(decode_ids):
                tokens[r, c] = token

                if traced:
                    decoded = trace.decode(tokens, active)
                else:
                    decoded = model.decode_slots(tokens, active)

                assert tuple(decoded.shape) == (
                    model.rows,
                    model.cols,
                    cfg.vocab_size,
                ), f"Unexpected decode shape: {tuple(decoded.shape)}"
                outputs.append(decoded[r, c].detach().cpu().clone())

                assert int(model.slots.position[r, c]) == 129 + step

            return outputs

        finally:
            if trace is not None:
                trace.release()
                model.decode_trace = None

            if bool(model.slots.live[r, c]):
                model.slots.free(slot)

    try:
        eager = run(False, False)

        # Compile every decode width before capturing prefill traces.
        # Once a prefill trace exists, ensure_warm must reject new programs.
        warm_keys = {("decode", w) for w in model.decode_widths()}
        idle = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)
        for width in model.decode_widths():
            inputs = SlotDecodeInputs()
            model.decode_inputs(tokens, idle, inputs=inputs, width=width)
            warm = model.decode_slots_device(inputs)
            model.warm_sampling_candidates(warm[0], warm[3])
            ttnn.synchronize_device(model.mesh)
            for tensor in warm:
                ttnn.deallocate(tensor)
            inputs.free()
        model._mark_warm(warm_keys)

        # Startup capture must happen before any decode trace.
        # Serving is allowed to replay, but never capture on a miss.
        model.slot_prefill_cache_enabled = True

        decode_warm = SlotDecodeTrace(model)
        try:
            decode_warm.warm_up_programs()
        finally:
            model.decode_trace = None

        model.warm_up_prefill()

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        assert cache.entries
        assert all(entry.ready for entry in cache.entries.values())

        # This call must replay the startup-captured prefill trace.
        cached_capture = run(True, False)

        entries = dict(cache.entries)
        assert entries
        assert all(e.ready for e in entries.values())

        matches = [e for sig, e in entries.items() if sig.length == 128]
        assert len(matches) == 1
        entry = matches[0]

        original_trace_id = entry.controller.trace.trace_id
        assert original_trace_id is not None
        assert original_trace_id is not None

        cached_traced = run(True, True)

        assert cache.entries == entries
        assert cache.get(entry.signature) is entry
        assert entry.controller.trace.trace_id == original_trace_id, "Prefill trace changed after traced decode"

        cached_hit = run(True, False)

        assert cache.entries == entries
        assert cache.get(entry.signature) is entry
        assert entry.controller.trace.trace_id == original_trace_id, "Prefill trace was recaptured"

        for name, outputs in (
            ("capture", cached_capture),
            ("traced", cached_traced),
            ("cache-hit", cached_hit),
        ):
            assert len(outputs) == len(eager)
            for step, (expected, actual) in enumerate(zip(eager, outputs)):
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=1e-2,
                    atol=1e-2,
                    msg=lambda message: (f"{name} step {step}: {message}"),
                )

    finally:
        if getattr(model, "decode_trace", None) is not None:
            model.decode_trace.release()
            model.decode_trace = None
        model.release_slot_prefill_trace_cache()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_prefill_cache_hit_with_live_decode_traces(mesh_device, monkeypatch):
    """Exact and padded prefills must coexist with live decode traces."""
    from unittest.mock import patch

    from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM

    model, hf_model, cfg = _model(mesh_device, prefill_chunk=1024, max_seq_len=2176)
    model.slot_prefill_cache_enabled = True

    rng = torch.Generator().manual_seed(6403)
    lengths = (128, 256, 512, 1024, 1152, 2048)
    decode_ids = torch.randint(0, cfg.vocab_size, (8,), generator=rng).tolist()

    slot = 0
    r, c = model.slots.chip(slot)

    active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
    active[r, c] = True

    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=model.cols)

    try:
        # Exercise the actual vLLM startup path.
        wrapper.warmup_model_prefill(enable_trace=False)

        trace = wrapper._decode_trace
        assert trace is not None
        assert trace._prepared_capture_inputs
        assert not trace.traces
        assert not model.slots.live.any()

        prepared = {width: dict(inp.tensors) for width, inp in trace._prepared_capture_inputs.items()}

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        assert len(cache.entries) == len(lengths)

        entries = {sig.length: entry for sig, entry in cache.entries.items()}
        assert set(entries) == set(lengths)
        assert all(entry.ready for entry in entries.values())

        prefill_trace_ids = {length: entry.controller.trace.trace_id for length, entry in entries.items()}
        assert all(tid is not None for tid in prefill_trace_ids.values())
        assert len(set(prefill_trace_ids.values())) == len(lengths)

        prefill_outputs = {n: entry.buffers.output for n, entry in entries.items()}
        assert all(t is not None for t in prefill_outputs.values())

        prefill_output_addresses = {n: tensor.buffer_address() for n, tensor in prefill_outputs.items()}

        print(
            f"Captured prefill traces: {prefill_trace_ids}",
            flush=True,
        )

        wrapper.warmup_model_decode(enable_trace=False)
        wrapper.warmup_model_decode(enable_trace=True)

        assert wrapper._decode_trace is trace
        assert trace.traces
        assert not trace._prepared_capture_inputs

        # Capture must reuse the exact prepared device tensors.
        for width, (_, inp, _) in trace.traces.items():
            assert width in prepared
            for tensor_name, tensor in prepared[width].items():
                assert inp.tensors[tensor_name] is tensor

        decode_trace_ids = {width: record[0] for width, record in trace.traces.items()}

        # (Actual prompt length, expected cached physical length).
        # None means the request must take the eager fallback.
        cases = (
            (128, 128),
            (255, 256),
            (500, 512),
            (1024, 1024),
            (2048, 2048),
            (2001, 2048),
            (384, 512),
            (768, 1024),
            (1076, 1152),
            (1152, 1152),
            (1536, 2048),
            (2049, None),
            (127, 128),
        )

        for length, physical_length in cases:
            if bool(model.slots.live[r, c]):
                model.slots.free(slot)

            prompt = torch.randint(0, cfg.vocab_size, (length,), generator=rng)

            expected_prefill = ref.run_causal_lm(hf_model, prompt[None])[0, -1]

            from contextlib import ExitStack

            with ExitStack() as stack:
                replays = {
                    n: stack.enter_context(
                        patch.object(
                            cached.controller,
                            "replay",
                            wraps=cached.controller.replay,
                        )
                    )
                    for n, cached in entries.items()
                }

                logits = model.prefill_slots(
                    {slot: prompt},
                    start=0,
                    save_at={slot: {}},
                )[slot]

                for n, replay in replays.items():
                    if n == physical_length:
                        replay.assert_called_once()
                    else:
                        replay.assert_not_called()

            _check(
                logits,
                expected_prefill,
                f"prefill length {length}, physical trace {physical_length}",
            )

            assert int(model.slots.position[r, c]) == length

            tokens = torch.zeros(model.rows, model.cols, dtype=torch.long)

            # Check two traced decode steps after each prefill.
            steps = 2

            for step, token in enumerate(decode_ids[:steps]):
                tokens[r, c] = token
                decoded = trace.decode(tokens, active)

                assert tuple(decoded.shape) == (
                    model.rows,
                    model.cols,
                    cfg.vocab_size,
                )
                assert int(model.slots.position[r, c]) == length + step + 1

                context = torch.cat(
                    [
                        prompt,
                        torch.tensor(
                            decode_ids[: step + 1],
                            dtype=prompt.dtype,
                        ),
                    ]
                )

                expected = ref.run_causal_lm(hf_model, context[None])[0, -1]

                _check(
                    decoded[r, c],
                    expected,
                    f"length {length}, traced decode step {step}",
                )

            # Every prefill and decode trace must survive each request.
            assert model._slot_prefill_trace_cache is cache
            assert len(cache.entries) == len(lengths)

            for n, cached in entries.items():
                assert cache.get(cached.signature) is cached
                assert cached.controller.trace.trace_id == prefill_trace_ids[n]
                assert cached.buffers.output is prefill_outputs[n]
                assert cached.buffers.output.buffer_address() == prefill_output_addresses[n]

            assert {width: record[0] for width, record in trace.traces.items()} == decode_trace_ids

            print(
                f"PASS: prefill length {length}, "
                f"trace {prefill_trace_ids.get(physical_length, 'eager')}, "
                f"{steps} correct decode steps",
                flush=True,
            )

        print(
            "PASS: exact, padded and eager prefills coexist with live decode traces",
            flush=True,
        )

    finally:
        model.release_slot_prefill_trace_cache()

        if wrapper._decode_trace is not None:
            trace = wrapper._decode_trace
            trace.release()
            # release() permits recapture and retains the model registration.
            # This test permanently discards the controller, so detach it.
            if model.decode_trace is trace:
                model.decode_trace = None
            wrapper._decode_trace = None

        if bool(model.slots.live[r, c]):
            model.slots.free(slot)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("physical_length", [128, 256, 512, 1024, 1152, 2048])
def test_c32_prefill_cache_hit_with_live_decode_traces(mesh_device, monkeypatch, physical_length):
    """Full-mesh cached prefill with heterogeneous prompt lengths."""
    from contextlib import ExitStack
    from unittest.mock import patch

    from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import signature

    monkeypatch.setenv("QWEN38_PREFILL_CACHE_C32", "1")
    monkeypatch.setenv(
        "QWEN38_PREFILL_CACHE_C32_LENGTHS",
        str(physical_length),
    )

    from models.demos.qwen38_flash_next.tt.model import SLOT_PREFILL_TRACE_LENGTHS

    model, hf_model, cfg = _model(
        mesh_device,
        prefill_chunk=1024,
        max_seq_len=physical_length + 128,
    )
    model.slot_prefill_cache_enabled = True

    assert model.rows * model.cols == 32

    slots = tuple(range(32))
    active = torch.ones(model.rows, model.cols, dtype=torch.bool)
    rng = torch.Generator().manual_seed(6404)

    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=model.cols)

    try:
        wrapper.warmup_model_prefill(enable_trace=False)

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        expected_c1 = sum(n < physical_length + 128 for n in SLOT_PREFILL_TRACE_LENGTHS)
        assert len(cache.entries) == expected_c1 + 1
        assert all(e.ready for e in cache.entries.values())

        entries = dict(cache.entries)
        trace_ids = {sig: e.controller.trace.trace_id for sig, e in entries.items()}
        addresses = {sig: e.buffers.output.buffer_address() for sig, e in entries.items()}

        assert all(tid is not None for tid in trace_ids.values())
        assert len(set(trace_ids.values())) == len(entries)

        wrapper.warmup_model_decode(enable_trace=False)
        wrapper.warmup_model_decode(enable_trace=True)

        trace = wrapper._decode_trace
        assert trace is not None
        assert trace.traces

        decode_trace_ids = {width: record[0] for width, record in trace.traces.items()}

        previous_bucket = max(
            (n for n in SLOT_PREFILL_TRACE_LENGTHS if n < physical_length),
            default=0,
        )

        lower = max(previous_bucket + 1, physical_length // 2)

        mixed_lengths = [lower + ((physical_length - lower) * slot // 31) for slot in slots]

        cases = (
            (
                f"equal{physical_length}",
                [physical_length] * 32,
                physical_length,
            ),
            (
                f"mixed{physical_length}",
                mixed_lengths,
                physical_length,
            ),
            (
                f"repeat{physical_length}",
                [physical_length] * 32,
                physical_length,
            ),
        )

        for name, lengths, physical in cases:
            for slot in slots:
                if bool(model.slots.live[model.slots.chip(slot)]):
                    model.slots.free(slot)

            prompts = {
                slot: torch.randint(
                    0,
                    cfg.vocab_size,
                    (lengths[slot],),
                    generator=rng,
                )
                for slot in slots
            }

            valid = model.slots.grid({s: lengths[s] for s in slots}, 0)
            expected_sig = signature(0, physical, valid, active)
            assert expected_sig in entries

            with ExitStack() as stack:
                replays = {
                    sig: stack.enter_context(
                        patch.object(
                            entry.controller,
                            "replay",
                            wraps=entry.controller.replay,
                        )
                    )
                    for sig, entry in entries.items()
                }

                logits = model.prefill_slots(
                    prompts,
                    start=0,
                    save_at={s: {} for s in slots},
                )

                for sig, replay in replays.items():
                    if sig == expected_sig:
                        replay.assert_called_once()
                    else:
                        replay.assert_not_called()

            assert set(logits) == set(slots)
            assert model.slots.live.all()

            for slot in slots:
                expected = ref.run_causal_lm(hf_model, prompts[slot][None])[0, -1]

                _check(
                    logits[slot],
                    expected,
                    f"C32 {name} prefill slot {slot}",
                )

                assert int(model.slots.position[model.slots.chip(slot)]) == lengths[slot]

            contexts = dict(prompts)

            for step in range(2):
                tokens = torch.randint(
                    0,
                    cfg.vocab_size,
                    (model.rows, model.cols),
                    generator=rng,
                )

                decoded = trace.decode(tokens, active)

                assert tuple(decoded.shape) == (
                    model.rows,
                    model.cols,
                    cfg.vocab_size,
                )

                for slot in slots:
                    r, c = model.slots.chip(slot)

                    contexts[slot] = torch.cat(
                        (
                            contexts[slot],
                            tokens[r, c].reshape(1),
                        )
                    )

                    expected = ref.run_causal_lm(hf_model, contexts[slot][None])[0, -1]

                    _check(
                        decoded[r, c],
                        expected,
                        f"C32 {name} decode {step} slot {slot}",
                    )

                    assert int(model.slots.position[r, c]) == lengths[slot] + step + 1

            assert set(cache.entries) == set(entries)

            for sig, entry in entries.items():
                assert cache.entries[sig] is entry
                assert entry.ready
                assert entry.controller.trace.trace_id == trace_ids[sig]
                assert entry.buffers.output.buffer_address() == addresses[sig]

            assert {width: record[0] for width, record in trace.traces.items()} == decode_trace_ids

            print(
                f"PASS C32: {name}, "
                f"physical={physical}, "
                f"trace={trace_ids[expected_sig]}, "
                "32 prefills and 64 decode comparisons",
                flush=True,
            )

        print(
            "PASS: C32 cached prefill and traced decode",
            flush=True,
        )

    finally:
        if wrapper._decode_trace is not None:
            trace = wrapper._decode_trace
            trace.release()

            if model.decode_trace is trace:
                model.decode_trace = None

            wrapper._decode_trace = None

        model.release_slot_prefill_trace_cache()

        for slot in slots:
            if bool(model.slots.live[model.slots.chip(slot)]):
                model.slots.free(slot)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(7200)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_c1_c32_prefill_cache_combined_residency(mesh_device, monkeypatch):
    """Keep every c1/c32 prefill bucket resident alongside decode traces."""
    from contextlib import ExitStack
    from unittest.mock import patch

    from models.demos.qwen38_flash_next.tt.model import SLOT_PREFILL_TRACE_LENGTHS
    from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import signature

    buckets = SLOT_PREFILL_TRACE_LENGTHS

    monkeypatch.setenv("QWEN38_PREFILL_CACHE_C32", "1")
    monkeypatch.setenv(
        "QWEN38_PREFILL_CACHE_C32_LENGTHS",
        ",".join(map(str, buckets)),
    )

    model, hf_model, cfg = _model(
        mesh_device,
        prefill_chunk=1024,
        max_seq_len=max(buckets) + 128,
    )
    model.slot_prefill_cache_enabled = True

    assert model.rows * model.cols == 32

    all_slots = tuple(range(32))
    rng = torch.Generator().manual_seed(6405)
    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=model.cols)

    def free_slots():
        for slot in all_slots:
            if bool(model.slots.live[model.slots.chip(slot)]):
                model.slots.free(slot)

    try:
        wrapper.warmup_model_prefill(enable_trace=False)

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        assert len(cache.entries) == 2 * len(buckets)
        assert all(e.ready for e in cache.entries.values())

        entries = dict(cache.entries)

        trace_ids = {sig: e.controller.trace.trace_id for sig, e in entries.items()}

        addresses = {sig: e.buffers.output.buffer_address() for sig, e in entries.items()}

        assert all(tid is not None for tid in trace_ids.values())
        assert len(set(trace_ids.values())) == len(entries)

        expected_signatures = set()

        for n in buckets:
            for slots in ((0,), all_slots):
                valid = model.slots.grid({slot: n for slot in slots}, 0)
                expected_signatures.add(signature(0, n, valid, valid > 0))

        assert set(entries) == expected_signatures

        print(
            f"PASS RESIDENCY: {len(entries)} prefill traces ready",
            flush=True,
        )

        wrapper.warmup_model_decode(enable_trace=False)
        wrapper.warmup_model_decode(enable_trace=True)

        trace = wrapper._decode_trace
        assert trace is not None
        assert trace.traces

        decode_trace_ids = {width: record[0] for width, record in trace.traces.items()}

        def assert_stable():
            assert set(cache.entries) == set(entries)

            for sig, entry in entries.items():
                assert cache.entries[sig] is entry
                assert entry.ready
                assert entry.controller.trace.trace_id == trace_ids[sig]
                assert entry.buffers.output.buffer_address() == addresses[sig]

                for inputs in entry.buffers.inputs.values():
                    inputs.assert_stable()

            assert {width: record[0] for width, record in trace.traces.items()} == decode_trace_ids

        assert_stable()

        # Deliberately alternate concurrency and physical length.
        cases = (
            (32, 128),
            (1, 2048),
            (32, 2048),
            (1, 128),
            (32, 512),
            (1, 1152),
            (32, 1152),
            (1, 256),
            (32, 256),
            (1, 1024),
            (32, 1024),
            (1, 512),
            (32, 128),
        )

        seen = set()
        comparisons = 0

        for concurrency, physical in cases:
            free_slots()

            slots = all_slots if concurrency == 32 else (0,)

            previous = max(
                (n for n in buckets if n < physical),
                default=0,
            )

            lower = max(previous + 1, physical // 2)

            lengths = {
                slot: (lower + (physical - lower) * i // (concurrency - 1) if concurrency > 1 else physical)
                for i, slot in enumerate(slots)
            }

            prompts = {
                slot: torch.randint(
                    0,
                    cfg.vocab_size,
                    (lengths[slot],),
                    generator=rng,
                )
                for slot in slots
            }

            valid = model.slots.grid(lengths, 0)
            active = valid > 0
            expected_sig = signature(0, physical, valid, active)

            assert expected_sig in entries

            with ExitStack() as stack:
                replays = {
                    sig: stack.enter_context(
                        patch.object(
                            entry.controller,
                            "replay",
                            wraps=entry.controller.replay,
                        )
                    )
                    for sig, entry in entries.items()
                }

                logits = model.prefill_slots(
                    prompts,
                    start=0,
                    save_at={slot: {} for slot in slots},
                )

                for sig, replay in replays.items():
                    if sig == expected_sig:
                        replay.assert_called_once()
                    else:
                        replay.assert_not_called()

            assert set(logits) == set(slots)
            assert torch.equal(model.slots.live, active)

            for slot in slots:
                expected = ref.run_causal_lm(hf_model, prompts[slot][None])[0, -1]

                _check(
                    logits[slot],
                    expected,
                    f"RESIDENCY C{concurrency} ISL{physical} prefill slot {slot}",
                )

                assert int(model.slots.position[model.slots.chip(slot)]) == lengths[slot]

                comparisons += 1

            tokens = torch.randint(
                0,
                cfg.vocab_size,
                (model.rows, model.cols),
                generator=rng,
            )

            decoded = trace.decode(tokens, active)

            for slot in slots:
                r, c = model.slots.chip(slot)

                context = torch.cat((prompts[slot], tokens[r, c].reshape(1)))

                expected = ref.run_causal_lm(hf_model, context[None])[0, -1]

                _check(
                    decoded[r, c],
                    expected,
                    f"RESIDENCY C{concurrency} ISL{physical} decode slot {slot}",
                )

                assert int(model.slots.position[r, c]) == lengths[slot] + 1

                comparisons += 1

            assert_stable()
            seen.add(expected_sig)

            print(
                f"PASS RESIDENCY: C{concurrency} ISL{physical}, "
                f"trace={trace_ids[expected_sig]}, "
                f"{len(entries)} resident traces",
                flush=True,
            )

        assert seen == expected_signatures
        assert comparisons == 460

        print(
            f"PASS COMBINED RESIDENCY: {len(entries)} prefill traces, "
            f"{len(decode_trace_ids)} decode traces, "
            f"{comparisons} numerical comparisons",
            flush=True,
        )

    finally:
        if wrapper._decode_trace is not None:
            trace = wrapper._decode_trace
            trace.release()

            if model.decode_trace is trace:
                model.decode_trace = None

            wrapper._decode_trace = None

        model.release_slot_prefill_trace_cache()
        free_slots()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_c32_prefill_cache_performance(mesh_device, monkeypatch):
    """Compare eager and cached full-mesh prefill latency."""
    import math
    import os
    import statistics
    import time
    from contextlib import ExitStack
    from unittest.mock import patch

    from models.demos.qwen38_flash_next.tt.model import SLOT_PREFILL_TRACE_LENGTHS
    from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM
    from models.demos.qwen38_flash_next.tt.slot_prefill_trace import signature

    buckets = SLOT_PREFILL_TRACE_LENGTHS

    monkeypatch.setenv("QWEN38_PREFILL_CACHE_C32", "1")
    monkeypatch.setenv(
        "QWEN38_PREFILL_CACHE_C32_LENGTHS",
        ",".join(map(str, buckets)),
    )

    warmups = int(os.environ.get("QWEN38_C32_BENCH_WARMUPS", "3"))
    iterations = int(os.environ.get("QWEN38_C32_BENCH_ITERS", "10"))

    assert warmups >= 0
    assert iterations > 0

    model, _, cfg = _model(
        mesh_device,
        prefill_chunk=1024,
        max_seq_len=max(buckets) + 128,
    )

    model.slot_prefill_cache_enabled = True

    assert model.rows * model.cols == 32

    slots = tuple(range(32))
    active = torch.ones(model.rows, model.cols, dtype=torch.bool)
    rng = torch.Generator().manual_seed(6405)

    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=model.cols)

    def free_slots():
        for slot in slots:
            if bool(model.slots.live[model.slots.chip(slot)]):
                model.slots.free(slot)

    def p95(values):
        ordered = sorted(values)
        return ordered[math.ceil(0.95 * len(ordered)) - 1]

    try:
        wrapper.warmup_model_prefill(enable_trace=False)

        cache = model._slot_prefill_trace_cache
        assert cache is not None
        assert len(cache.entries) == 2 * len(buckets)

        entries = dict(cache.entries)
        assert all(e.ready for e in entries.values())

        trace_ids = {sig: e.controller.trace.trace_id for sig, e in entries.items()}

        addresses = {sig: e.buffers.output.buffer_address() for sig, e in entries.items()}

        wrapper.warmup_model_decode(enable_trace=False)
        wrapper.warmup_model_decode(enable_trace=True)

        trace = wrapper._decode_trace
        assert trace is not None
        assert trace.traces

        decode_trace_ids = {width: record[0] for width, record in trace.traces.items()}

        for length in buckets:
            timings = {"eager": [], "cached": []}

            valid = model.slots.grid({s: length for s in slots}, 0)
            expected_sig = signature(0, length, valid, active)
            assert expected_sig in entries

            for iteration in range(warmups + iterations):
                prompts = {
                    slot: torch.randint(
                        0,
                        cfg.vocab_size,
                        (length,),
                        generator=rng,
                    )
                    for slot in slots
                }

                modes = ("eager", "cached") if iteration % 2 == 0 else ("cached", "eager")

                outputs = {}

                for mode in modes:
                    free_slots()

                    model.slot_prefill_cache_enabled = mode == "cached"

                    with ExitStack() as stack:
                        replays = {
                            sig: stack.enter_context(
                                patch.object(
                                    entry.controller,
                                    "replay",
                                    wraps=entry.controller.replay,
                                )
                            )
                            for sig, entry in entries.items()
                        }

                        ttnn.synchronize_device(mesh_device)
                        started = time.perf_counter()

                        logits = model.prefill_slots(
                            prompts,
                            start=0,
                            save_at={s: {} for s in slots},
                        )

                        ttnn.synchronize_device(mesh_device)
                        elapsed_ms = (time.perf_counter() - started) * 1000.0

                        for sig, replay in replays.items():
                            if mode == "cached" and sig == expected_sig:
                                replay.assert_called_once()
                            else:
                                replay.assert_not_called()

                    assert set(logits) == set(slots)
                    assert model.slots.live.all()

                    for slot in slots:
                        assert int(model.slots.position[model.slots.chip(slot)]) == length

                    assert set(cache.entries) == set(entries)

                    for sig, entry in entries.items():
                        assert cache.entries[sig] is entry
                        assert entry.ready
                        assert entry.controller.trace.trace_id == trace_ids[sig]
                        assert entry.buffers.output.buffer_address() == addresses[sig]

                    assert {width: record[0] for width, record in trace.traces.items()} == decode_trace_ids

                    if iteration == warmups:
                        outputs[mode] = {slot: logits[slot].clone() for slot in slots}

                    if iteration >= warmups:
                        timings[mode].append(elapsed_ms)

                        print(
                            f"C32_BENCH_SAMPLE "
                            f"isl={length} "
                            f"mode={mode} "
                            f"iteration={iteration - warmups} "
                            f"latency_ms={elapsed_ms:.6f}",
                            flush=True,
                        )

                if iteration == warmups:
                    for slot in slots:
                        _check(
                            outputs["cached"][slot],
                            outputs["eager"][slot],
                            f"C32 benchmark parity " f"ISL={length} slot={slot}",
                        )

            eager = statistics.median(timings["eager"])
            cached = statistics.median(timings["cached"])

            for mode, values in timings.items():
                median_ms = statistics.median(values)

                print(
                    f"C32_BENCH_RESULT "
                    f"users=32 isl={length} mode={mode} "
                    f"samples={len(values)} "
                    f"median_ms={median_ms:.6f} "
                    f"mean_ms={statistics.mean(values):.6f} "
                    f"p95_ms={p95(values):.6f} "
                    f"min_ms={min(values):.6f} "
                    f"max_ms={max(values):.6f} "
                    f"tokens_per_sec="
                    f"{32 * length * 1000 / median_ms:.6f}",
                    flush=True,
                )

            print(
                f"C32_BENCH_SPEEDUP "
                f"users=32 isl={length} "
                f"eager_ms={eager:.6f} "
                f"cached_ms={cached:.6f} "
                f"speedup={eager / cached:.6f} "
                f"reduction_pct="
                f"{100 * (1 - cached / eager):.6f}",
                flush=True,
            )

    finally:
        model.slot_prefill_cache_enabled = True

        if wrapper._decode_trace is not None:
            trace = wrapper._decode_trace
            trace.release()

            if model.decode_trace is trace:
                model.decode_trace = None

            wrapper._decode_trace = None

        model.release_slot_prefill_trace_cache()
        free_slots()
