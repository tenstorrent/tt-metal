# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefix caching (tt/prefix_cache.py) on the Galaxy: a prompt resumed from a GDN / PLE state snapshot must give what
a full prefill of it gives.

The bounded random-weight stack of test_galaxy_slots (layers 0-3: GDN, GDN + PLE, GDN, attention; QSA budget 256),
one user per chip, with a pool of snapshots. The snapshot positions are passed to prefill_slots directly (the
serving strides of 8K tokens do not fit this 1024-token model):

1. First users prefill from 0 and snapshot their state at some positions.
2. New users with the same prefixes take over those chips and resume from the snapshots (requests resuming at
   different positions in separate calls, a new user prefilled in between while the others wait), next to a user of
   another column that decodes between the prefills.
3. Every resumed prompt's last-token logits match HF on the full sequence and a full prefill of the same prompt on
   another chip (device against device, tighter), and decode steps of every user match HF (eager, or traced after
   warm_up_prefill, which runs the snapshot programs too: a resume runs the passes of a prefill from 0, so with the
   traces captured and never released a resume compiles nothing; ensure_warm and _check_no_new_programs fail if it
   does).
4. A chip whose KV no longer holds the prefix (another prompt ran there) has dropped the snapshots past it.
5. test_row_split_drops_every_snapshot: a row-split prefill (one request alone) overwrites every chip's KV, so every
   snapshot is dropped and a prompt whose prefix was snapshotted before it is prefilled from 0 (and matches HF). Its
   model is test_slot_split_prefill's (the split needs a QSA budget that is a multiple of rows * 128).
6. test_conversation_alone_takes_the_faster_path: a multi-turn conversation at concurrency 1 through the vLLM wrapper
   (TEN-96): each turn takes the slot prefill or the row split as the cost table estimates (a table scaled to this
   model's passes), every turn's logits match HF, and nothing compiles after warm_up_prefill.

Resume and snapshot positions are multiples of the model's prefill_chunk (256 here, 128 in the row-split test).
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
from models.demos.qwen38_flash_next.tt.qwen38_vllm import Qwen38FlashNextForCausalLM
from models.demos.qwen38_flash_next.tt.run_config import PrefillPathCosts
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

PCC_HF = 0.99
PCC_DEVICE = 0.999
N_EXPERTS = 64
N_LAYERS = 4
BUDGET = 256
MAX_SEQ_LEN = 1024
SNAPSHOTS = 3


def _check(actual, expected, what, threshold=PCC_HF):
    p = pcc(actual, expected)
    print(f"{what}: PCC {p:.6f}")
    assert p >= threshold, f"{what}: PCC {p:.6f} < {threshold}"


def _model(mesh_device):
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
        prefill_chunk=2 * PREFILL_CHUNK,
        slot_users=True,
        prefix_snapshots=SNAPSHOTS,
    )
    model.strict_warm_keys = True
    return model, hf_model, cfg


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("decode_mode", ["eager", "traced"])
def test_resumed_prefill_matches_a_full_one(mesh_device, decode_mode):
    model, hf_model, cfg = _model(mesh_device)
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(11)
    steps = 3

    def tokens(n):
        return torch.randint(0, cfg.vocab_size, (n,), generator=g)

    def reference(seq):
        return ref.run_causal_lm(hf_model, seq[None])[0]  # [len, vocab]

    if decode_mode == "traced":
        model.warm_up_prefill()  # every serving prefill variant and the snapshot programs, before the capture
    else:
        model.warm_prefix_snapshots()
    traced = SlotDecodeTrace(model) if decode_mode == "traced" else None
    decode_step = model.decode_slots if traced is None else traced.decode
    index = model.prefix_cache

    # 1. First users: snapshots at 256 / 512 (slot 0), 256 (slot 6, a prompt that ends inside its second pass) and
    #    256 (slot 13); slot 7 (row 1, as slot 6) decodes throughout.
    old = {0: tokens(600), 6: tokens(450), 13: tokens(520), 7: tokens(300 + 4 * steps)}
    out = model.prefill_slots(
        {s: old[s][: (300 if s == 7 else None)] for s in old}, save_at={0: [256, 512], 6: [256], 13: [256]}
    )
    for s in (0, 6, 13):
        _check(out[s], reference(old[s])[-1], f"first prefill, slot {s}")
    assert sorted(e.position for e in index.entries[(0, 0)] if e) == [256, 512]
    assert sorted(e.position for e in index.entries[(1, 2)] if e) == [256]
    for s in (0, 6, 13):
        model.slots.free(s)
    pos = {7: 300}
    seqs = {7: old[7]}

    def decode(slots, what):
        t = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        for s in slots:
            t[divmod(s, cols)] = seqs[s][pos[s]]
            active[divmod(s, cols)] = True
        logits = decode_step(t, active)
        for s in slots:
            _check(logits[divmod(s, cols)], refs[s][pos[s]], f"{what}: slot {s} at {pos[s]}")
            pos[s] += 1

    refs = {7: reference(seqs[7])}
    decode([7], "decode before the resumes")

    # 2. New users with the old prefixes: slot 0 resumes at 512, slot 13 at 256 and slot 6 at 256 (two calls, slot 6
    #    with its old prompt up to 384 and the fewest tokens a resume computes); slot 20 (another chip) prefills slot
    #    0's new prompt from 0 for the device comparison.
    new = {
        0: torch.cat([old[0][:512], tokens(200)]),
        13: torch.cat([old[13][:256], tokens(150)]),
        6: torch.cat([old[6][:384], tokens(3)]),
    }
    for s, p in new.items():
        seqs[s] = torch.cat([p, tokens(steps)])
        refs[s] = reference(seqs[s])
    for s, start in ((13, 256), (6, 256)):
        plan = model.plan_prefix_resume(s, new[s], cached=384 if s == 6 else start)
        assert plan.resume == start, f"slot {s}: resumes at {plan.resume}"
        out = model.prefill_slots({s: new[s]}, start=start, save_at=plan.saves)
        _check(out[s], refs[s][new[s].numel() - 1], f"slot {s} resumed at {start}")
        pos[s] = new[s].numel()
        decode([7], f"decode next to the resume of slot {s}")
    out_full = model.prefill_slots({20: new[0]})[20]  # a new user while the resumed ones wait
    plan = model.plan_prefix_resume(0, new[0], cached=512)
    assert plan.resume == 512
    out = model.prefill_slots({0: new[0]}, start=512, save_at=plan.saves)
    _check(out[0], refs[0][new[0].numel() - 1], "slot 0 resumed at 512")
    _check(out[0], out_full, "slot 0 resumed against slot 20 prefilled from 0", PCC_DEVICE)
    pos[0] = new[0].numel()
    seqs[20], refs[20], pos[20] = seqs[0], refs[0], new[0].numel()
    # The counters start at 0 (warm_up_prefill clears the index). Resumed: slots 13, 6 and 0's resume positions.
    # Recomputed: the first prefill's prompts, then each resumed prompt past its resume position, and slot 20's full one.
    assert index.resumed_tokens == 256 + 256 + 512
    assert index.recomputed_tokens == (600 + 450 + 520 + 300) + (150 + 131) + new[0].numel() + (new[0].numel() - 512)

    # 3. Decode every user: the resumed users' GDN / PLE state (restored, then advanced by their prefill) and n-gram
    #    context must be right; the resumed and the full user must stay together.
    for _ in range(steps):
        decode([0, 6, 7, 13, 20], "decode after the resumes")

    # 4. Another prompt on slot 13's chip: the snapshot past what the two prompts share goes.
    model.slots.free(13)
    other = torch.cat([new[13][:128], tokens(300)])
    model.prefill_slots({13: other})
    assert all(e is None or e.position <= 128 for e in index.entries[(3, 1)])
    assert model.plan_prefix_resume(13, new[13], cached=256).resume == 0


SPLIT_BUDGET = 1024  # a multiple of rows * 128 (row_split.plan_row_split), as test_slot_split_prefill
SPLIT_MAX_SEQ_LEN = 4096


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_row_split_drops_every_snapshot(mesh_device):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=SPLIT_MAX_SEQ_LEN)
    args.moe_num_experts = N_EXPERTS
    cfg = ref.text_config(
        num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, indexer_budget=SPLIT_BUDGET
    )
    hf_model = ref.causal_lm(cfg, N_LAYERS)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=N_LAYERS,
        text_config=cfg,
        indexer_cfg=replace(IndexerConfig.from_args(args), budget=SPLIT_BUDGET),
        prefill_chunk=PREFILL_CHUNK,
        slot_users=True,
        prefix_snapshots=2,
    )
    g = torch.Generator().manual_seed(5)

    def tokens(n):
        return torch.randint(0, cfg.vocab_size, (n,), generator=g)

    def reference(seq):
        return ref.run_causal_lm(hf_model, seq[None])[0]  # [len, vocab]

    print(f"warm-up: prefill {model.warm_up_prefill()}")
    index = model.prefix_cache
    assert index.tokens == {}, "the warm-up's prompts stay in the index"

    # A user in slot 3 snapshots its state at 512 and 1024; a new user with that prefix could resume at 1024.
    old = tokens(1100)
    model.prefill_slots({3: old}, save_at={3: [512, 1024]})
    chip3 = model.slots.chip(3)
    assert sorted(e.position for e in index.entries[chip3] if e) == [512, 1024]
    model.slots.free(3)
    again = torch.cat([old[:1024], tokens(60)])
    assert model.plan_prefix_resume(3, again, cached=1024).resume == 1024

    # One request alone, with the row split into slot 9: it writes every chip's attention caches.
    lone = tokens(1500)
    assert model.split_fits(lone.numel())
    _check(model.prefill_slot_split(9, lone), reference(lone)[-1], "row split, slot 9")
    assert all(e is None for entries in index.entries.values() for e in entries)
    assert list(index.tokens) == [model.slots.chip(9)]
    model.slots.free(9)

    # The prefix of slot 3 is gone with its KV: a prefill from 0, matching HF.
    plan = model.plan_prefix_resume(3, again, cached=1024)
    assert plan.resume == 0 and plan.held == 0
    out = model.prefill_slots({3: again}, save_at=plan.saves)
    _check(out[3], reference(again)[-1], "slot 3 after the row split, from 0")


# test_conversation_alone_takes_the_faster_path: a resume costs 1.25 s per 128-token pass, a row split 10 s for one
# 1024-token step (8 rows x 128) and 2 s per step after, so the table decides between the two paths at this model's
# lengths as run_config.PREFILL_PATH_COSTS does at the served model's.
SCALED_COSTS = PrefillPathCosts(resume=((0, ((128, 1.25), (8192, 80.0))),), split=((1024, 10.0), (8192, 24.0)))


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_conversation_alone_takes_the_faster_path(mesh_device):
    """Turns of one conversation, alone on the mesh, through Qwen38FlashNextForCausalLM.prefill_forward (vLLM slot 5,
    vLLM's hit: the previous turn's prompt in whole 128-token blocks):

    1. 1000 tokens: not above split_min_tokens, a slot prefill from 0 (no hit, no snapshot).
    2. +900 (1900): still a slot prefill; it learns vLLM's hit (a snapshot at 896).
    3. +400 (2300): can split; resume at 896 (1404 left, 11 passes: 13.75 s) beats the split (to 2176 and a resumed
       pass: 15 s).
    4. +1600 (3900): resume at 1792 (2108 left, 17 passes: 21.25 s) loses to the split, which drops every snapshot: a
       conversation turn, it splits to 3840, snapshots there and resumes the last 60 tokens (17.25 s).
    5. +100 (4000): resumes from the split turn's snapshot at 3840.
    """
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=SPLIT_MAX_SEQ_LEN)
    args.moe_num_experts = N_EXPERTS
    cfg = ref.text_config(
        num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE, indexer_budget=SPLIT_BUDGET
    )
    hf_model = ref.causal_lm(cfg, N_LAYERS)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=N_LAYERS,
        text_config=cfg,
        indexer_cfg=replace(IndexerConfig.from_args(args), budget=SPLIT_BUDGET),
        prefill_chunk=PREFILL_CHUNK,
        slot_users=True,
        prefix_snapshots=2,
    )
    rows, cols = mesh_device.shape
    wrapper = Qwen38FlashNextForCausalLM(model, per_lane=cols)
    wrapper.split_min_tokens = 2048
    wrapper.path_costs = SCALED_COSTS
    g = torch.Generator().manual_seed(23)
    vllm_slot = 5
    chip = model.slots.chip(wrapper._chip_slot(vllm_slot))

    print(f"warm-up: prefill {model.warm_up_prefill()}")
    programs = model._program_count()
    assert programs is not None, "the device does not report its program cache"

    def turn(prompt, cached):
        out = wrapper.prefill_forward(
            prompt[None].to(torch.int32),
            page_table=None,
            kv_cache=[],
            prompt_lens=[prompt.numel()],
            start_pos=torch.tensor([cached], dtype=torch.int32),
            empty_slots=[vllm_slot],
            occupied_slots=[],
        )
        n = prompt.numel()
        _check(out[0, 0], ref.run_causal_lm(hf_model, prompt[None])[0][-1], f"turn of {n} tokens")
        assert model._program_count() == programs, f"turn of {n} tokens compiled programs after the warm-up"
        return wrapper.row_split_decision

    def snapshots():
        return sorted(e.position for e in model.prefix_cache.entries[chip] if e)

    prompt = torch.randint(0, cfg.vocab_size, (1000,), generator=g)
    assert turn(prompt, 0) is None and not wrapper.row_split_prefilled

    # (extra tokens, expected (resume, split, snapshot) or None: cannot split, expected snapshots after the turn)
    turns = [(900, None, [896]), (400, (896, False, 2176), [896, 1792]), (1600, (1792, True, 3840), [3840])]
    turns.append((100, (3840, False, 3968), [3840]))
    for extra, expected, after in turns:
        cached = prompt.numel() // 128 * 128
        prompt = torch.cat([prompt, torch.randint(0, cfg.vocab_size, (extra,), generator=g)])
        decision = turn(prompt, cached)
        print(f"{prompt.numel()} tokens, vLLM hit {cached}: {decision}")
        if expected is None:
            assert decision is None and not wrapper.row_split_prefilled
        else:
            resume, split, snapshot = expected
            assert (decision.resume, decision.split, decision.snapshot) == expected
            assert wrapper.row_split_prefilled is split
        assert snapshots() == after, f"turn of {prompt.numel()} tokens: snapshots {snapshots()}, expected {after}"
