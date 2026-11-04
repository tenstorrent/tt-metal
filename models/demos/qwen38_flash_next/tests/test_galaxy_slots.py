# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One user per chip (tt/slots.py) on the Galaxy: Qwen38FlashNextModel(slot_users=True) with independent users.

A bounded stack with random weights (layers 0-3: GDN, GDN + PLE, GDN, attention; 64 experts, a small n-gram
vocabulary, the QSA budget lowered to 256 on both sides) against HF Qwen4ExpForCausalLM run on each user's own
sequence. The scenario covers what serving needs:
- users of different lengths in different rows and columns prefilled together, in chunks of 128 (each drops out
  after its prompt; the last-token logits of each must match HF),
- decode with every user at its own position,
- a new user prefilled while the others wait (their state must survive), then decoding with them,
- a slot reused by a new, longer user (nothing of the old one may leak),
- a slot reused by a shorter user above the QSA budget, decoding across block boundaries: the cache rows, pooled
  blocks and running block sum the old user left past the new prompt, and its GDN / PLE state, must not reach it.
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


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_slots_match_hf_per_user(mesh_device):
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
    g = torch.Generator().manual_seed(5)
    steps = 3

    def sequence(length):
        return torch.randint(0, cfg.vocab_size, (length + 3 * steps,), generator=g)  # up to 3 rounds of steps

    def reference(seq):
        return ref.run_causal_lm(hf_model, seq[None])[0]  # [len, vocab]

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
        logits = model.decode_slots(tokens, active)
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
