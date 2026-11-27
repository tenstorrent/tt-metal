# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Row-split prefill into a slot of the one-user-per-chip layout (Qwen38FlashNextModel.prefill_slot_split), on the
Galaxy, against HF Qwen4ExpForCausalLM on each user's own sequence.

A bounded stack with random weights (layers 0-3: GDN, GDN + PLE, GDN, attention; 64 experts, a small n-gram
vocabulary) with the QSA budget lowered to 1024 (the row split needs a budget that is a multiple of rows * 128) and
128 tokens per row and step, so the prompts take several steps, dense and sparse. The scenario covers what concurrency-1
serving needs:
- a prompt above the budget prefilled with the split into one slot, then decoded there (eager, then traced): the
  user's KV and QSA block caches, running block sum, GDN state, PLE history and n-gram context must all be in its slot;
- a prompt ending on a QSA block boundary (no trailing partial block: the running block sum must start from zero);
- after a split, users prefilled the usual way (prefill_slots) into other slots, one of them in the split user's
  column on another mesh row: whatever the split left in the slots it did not own must not reach them;
- a split again into a slot whose user decoded before (every state of the old user replaced);
- as in serving, every prefill variant (row split included) and every decode trace run at startup: no split or prefill
  after it compiles a program or captures a trace.
Hardware only (sparse_sdpa).
"""

import os
from dataclasses import replace

import pytest
import torch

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
BUDGET = 1024  # a multiple of rows * 128 (row_split.plan_row_split)
MAX_SEQ_LEN = 4096
DECODE_STEPS = 3


def _check(actual, expected, what):
    p = pcc(actual, expected)
    print(f"{what}: PCC {p:.6f}")
    assert p >= PCC, f"{what}: PCC {p:.6f} < {PCC}"


def _model(mesh_device):
    """The bounded random-weight stack, one user per chip, 128 tokens per row and split step -> (model, hf, cfg)."""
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
        prefill_chunk=PREFILL_CHUNK,  # also the split's tokens per row and step
        slot_users=True,
    )
    return model, hf_model, cfg


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_slot_split_matches_hf(mesh_device):
    model, hf_model, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(7)
    # The serving startup: every prefill variant (row split included), then the decode trace of every QSA width. After
    # it nothing may compile or capture: the splits of prompts of new lengths below run only programs it ran.
    print(f"warm-up: prefill {model.warm_up_prefill()}")
    traced = SlotDecodeTrace(model)
    print(f"warm-up: decode traces {traced.warm_up()}")
    startup = traced.events()
    programs = mesh_device.num_program_cache_entries()

    def nothing_new(what):
        now = mesh_device.num_program_cache_entries()
        assert now == programs, f"{what}: {now - programs} program(s) compiled after startup"
        assert traced.events() == startup, f"{what}: {traced.events()} after startup {startup}"

    def sequence(length):
        return torch.randint(0, cfg.vocab_size, (length + 3 * DECODE_STEPS,), generator=g)

    def reference(seq):
        return ref.run_causal_lm(hf_model, seq[None])[0]  # [len, vocab]

    def decode(users, step_fn, what):
        """users {slot: (seq, ref, position)} -> decode DECODE_STEPS steps of all of them, checked against HF."""
        for _ in range(DECODE_STEPS):
            tokens = torch.zeros(rows, cols, dtype=torch.long)
            active = torch.zeros(rows, cols, dtype=torch.bool)
            for s, (seq, _, p) in users.items():
                tokens[divmod(s, cols)], active[divmod(s, cols)] = seq[p], True
            logits = step_fn(tokens, active)
            for s, (seq, r, p) in list(users.items()):
                _check(logits[divmod(s, cols)], r[p], f"{what}: slot {s} decode at {p}")
                users[s] = (seq, r, p + 1)

    # 1. One prompt above the budget into slot 6 (row 1, column 2) with the split: 2 dense + several sparse steps,
    #    ending inside a QSA block. Decode eagerly, then on traces.
    n1 = 2109
    seq1 = sequence(n1)
    ref1 = reference(seq1)
    out = model.prefill_slot_split(6, seq1[:n1])
    _check(out, ref1[n1 - 1], f"slot 6 split prefill {n1}")
    assert int(model.slots.position[divmod(6, cols)]) == n1 and model.slots.live.sum() == 1
    users = {6: (seq1, ref1, n1)}
    decode(users, model.decode_slots, "eager after the split")
    decode(users, traced.decode, "traced after the split")
    nothing_new("split of 2109 tokens")

    # 2. Users prefilled the usual way next to it: slot 10 (row 2, column 2: the split user's column, which the split
    #    wrote on every row) and slot 25 (row 6, column 1). The split user keeps decoding with them.
    others = {10: 600, 25: 1300}
    seqs = {s: sequence(n) for s, n in others.items()}
    refs = {s: reference(q) for s, q in seqs.items()}
    out = model.prefill_slots({s: seqs[s][:n] for s, n in others.items()})
    for s, n in others.items():
        _check(out[s], refs[s][n - 1], f"slot {s} prefill_slots {n} after a split")
        users[s] = (seqs[s], refs[s], n)
    decode(users, traced.decode, "three users after a split")
    nothing_new("slot prefills after a split")

    # 3. A split again into slot 6, now a prompt that ends on a QSA block boundary (no partial block), replacing the
    #    old user; then it decodes alone.
    n3 = 3072
    seq3 = sequence(n3)
    ref3 = reference(seq3)
    for s in others:  # the split refuses while another slot holds a live user
        model.slots.free(s)
    out = model.prefill_slot_split(6, seq3[:n3])
    _check(out, ref3[n3 - 1], f"slot 6 split prefill {n3} (block boundary, slot reused)")
    decode({6: (seq3, ref3, n3)}, traced.decode, "traced after the second split")
    nothing_new("second split of 3072 tokens")
    traced.release()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(6 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="real weights: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_slot_split_real_weights(mesh_device):
    """The serving configuration with the checkpoint at HF_MODEL (QWEN38_N_LAYERS, default 48): one user per chip, the
    model's own QSA budget and row-split steps of 2048 tokens per row, a prompt of QWEN38_SPLIT_ISL tokens (default
    18432: full 2048-token row steps, dense then sparse attention). The row split into a slot against the usual slot
    prefill (prefill_slots) of the same prompt into the same slot: last-token logits, then QWEN38_SPLIT_DECODE_STEPS
    (default 32) teacher-forced decode steps in that slot. Same bar as the row-layout real-weight test: the two valid
    paths differ by the noise of a 48-layer prefill (REAL_SPLIT_PCC)."""
    import statistics
    import time

    from models.demos.qwen38_flash_next.tests.test_row_split_prefill import REAL_SPLIT_PCC, _text_tokens

    n_layers = int(os.environ.get("QWEN38_N_LAYERS", "48"))
    n = int(os.environ.get("QWEN38_SPLIT_ISL", "18432"))
    steps = int(os.environ.get("QWEN38_SPLIT_DECODE_STEPS", "32"))
    max_seq_len = -(-(n + steps + 16 * PREFILL_CHUNK) // 1024) * 1024
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    model = Qwen38FlashNextModel(
        mesh_device, args, args.checkpoint(), n_layers=n_layers, cache_dir=args.weight_cache_path(), slot_users=True
    )
    assert model.split_fits(n), f"{n} tokens do not take the row split (budget {model._qsa_budget()})"
    tokens = _text_tokens(n + steps)
    prompt, follow = tokens[:n], tokens[n:]
    slot = 13  # chip (3, 1)
    rc = model.slots.chip(slot)

    def decode():
        """Teacher-forced steps of the slot -> logits [steps, vocab]."""
        active = torch.zeros(model.rows, model.cols, dtype=torch.bool)
        active[rc] = True
        out = []
        for t in follow:
            grid = torch.zeros(model.rows, model.cols, dtype=torch.long)
            grid[rc] = int(t)
            out.append(model.decode_slots(grid, active)[rc])
        return torch.stack(out)

    t0 = time.perf_counter()
    expected = model.prefill_slots({slot: prompt})[slot]
    t_slots = time.perf_counter() - t0
    expected_decode = decode()
    t0 = time.perf_counter()
    actual = model.prefill_slot_split(slot, prompt)
    t_split = time.perf_counter() - t0
    assert int(model.slots.position[rc]) == n
    actual_decode = decode()

    assert torch.isfinite(actual).all() and torch.isfinite(actual_decode).all(), "non-finite logits"
    p = pcc(actual, expected)
    same_top1 = int(actual.argmax()) == int(expected.argmax())
    per_step = [pcc(actual_decode[s], expected_decode[s]) for s in range(steps)]
    median = statistics.median(per_step)
    top1 = (actual_decode.argmax(-1) == expected_decode.argmax(-1)).float().mean().item()
    print(
        f"ISL {n}, {n_layers} layers: prefill_slots {t_slots:.1f} s, row split {t_split:.1f} s (both incl. first-run "
        f"compiles); last-token PCC {p:.5f}, same argmax {same_top1}; decode {steps} steps: median PCC {median:.5f}, "
        f"worst {min(per_step):.5f}, top-1 agreement {top1:.3f}"
    )
    assert p >= REAL_SPLIT_PCC and same_top1, f"last-token PCC {p:.5f}, same argmax {same_top1}"
    assert median >= REAL_SPLIT_PCC, f"decode median PCC {median:.5f}"


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_slot_split_back_to_back_matches_hf(mesh_device):
    """Two split prefills back to back in one model, with nothing in between: a long prompt, then a shorter one into
    another slot (another mesh column). The split keeps its buffers between prompts (the conv halo carries,
    the B = 1 GDN state, the PLE carry and history are allocated once and zeroed / overwritten in place), so the second
    prompt must start from zeros: its prefill and decode match HF on its own sequence, as a fresh model's would."""
    model, hf_model, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(11)
    traced = SlotDecodeTrace(model)

    def sequence(length):
        return torch.randint(0, cfg.vocab_size, (length + 3 * DECODE_STEPS,), generator=g)

    # 1. 3001 tokens into slot 6 (row 1, column 2): ends inside a QSA block, last step padded.
    n1 = 3001
    seq1 = sequence(n1)
    ref1 = ref.run_causal_lm(hf_model, seq1[None])[0]
    out = model.prefill_slot_split(6, seq1[:n1])
    _check(out, ref1[n1 - 1], f"first split prefill {n1} (slot 6)")

    # 2. Right after it, 2200 tokens into slot 13 (row 3, column 1): fewer steps, ends on a block boundary. Whatever the
    #    first prompt left in the kept buffers must not reach it. The first user is done (the split refuses while
    #    another slot holds a live user).
    n2, slot = 2200, 13
    seq2 = sequence(n2)
    ref2 = ref.run_causal_lm(hf_model, seq2[None])[0]
    model.slots.free(6)
    out = model.prefill_slot_split(slot, seq2[:n2])
    _check(out, ref2[n2 - 1], f"second split prefill {n2} (slot {slot}) right after the first")
    assert int(model.slots.position[divmod(slot, cols)]) == n2 and model.slots.live.sum() == 1

    p = n2
    for step_fn, what in ((model.decode_slots, "eager"), (traced.decode, "traced")):
        for _ in range(DECODE_STEPS):
            tokens = torch.zeros(rows, cols, dtype=torch.long)
            active = torch.zeros(rows, cols, dtype=torch.bool)
            tokens[divmod(slot, cols)], active[divmod(slot, cols)] = seq2[p], True
            logits = step_fn(tokens, active)
            _check(logits[divmod(slot, cols)], ref2[p], f"{what} decode at {p} after two splits")
            p += 1
    traced.release()
