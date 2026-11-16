# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Greedy decode tokens picked on device (Qwen38FlashNextModel._greedy_device / _greedy_host) in the one-user-per-chip
layout, on the Galaxy: the ids must be the ones torch.argmax picks from the full logits of the same step.

A bounded stack with random weights (layers 0-3: GDN, GDN + PLE, GDN, attention; 64 experts, a small n-gram
vocabulary) and the real vocabulary (248,320: each chip holds a quarter of it for its row's 4 users). All 32 slots are
prefilled, then decoded eagerly and on traces. In every step both readbacks of the same device outputs are compared:
- the greedy ids (2 values per user and chip read back) against torch.argmax of the full logits;
- each chip's candidate value against the maximum of its vocabulary part, bit for bit (the cross-chip choice compares
  these values, so they must be the logits' own fp32 values; ties go to the lowest index, as in torch.argmax).
- the sampling candidates (sampling_candidates: computed on demand from the step's logits, outside the trace;
  tt/sampling.py): every candidate value is the
  logit at its id, bit for bit, and the merged candidates' top MAX_CANDIDATE_TOP_K ids are torch.topk's of the full
  logits (users whose cut the bf16 selection cannot vouch for, candidates_cover, are counted, not compared).
A user whose top two logits are exactly equal would be a tie; their count is printed.
Hardware only (sparse_sdpa).
"""

import os

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.sampling import MAX_CANDIDATE_TOP_K, candidates_cover, merge_candidates
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

N_EXPERTS = 64
N_LAYERS = 4
MAX_SEQ_LEN = 1024
PROMPT = 64
STEPS = 4


def _candidates(model, idx, val):
    """Each chip's (index in its vocab part, value) per user -> host [rows, users, chips]."""
    compose = ttnn.ConcatMesh2dToTensor(model.mesh, mesh_shape=tuple(model.mesh.shape), dims=(0, 3))
    shape = (model.rows, model.cols, model.cols)
    return ttnn.to_torch(idx, mesh_composer=compose).reshape(shape), ttnn.to_torch(val, mesh_composer=compose).reshape(
        shape
    )


def _logits_reference(model, logits):
    """The device logits read back the old way (host untilize, ConcatMesh2dToTensor) -> [rows, cols, vocab] fp32."""
    compose = ttnn.ConcatMesh2dToTensor(model.mesh, mesh_shape=tuple(model.mesh.shape), dims=(0, 3))
    return ttnn.to_torch(logits, mesh_composer=compose).reshape(model.rows, -1, model.vocab).float()


def _check_sampling_candidates(model, logits_host, candidates, what):
    """The step's sampling candidates (model.sampling_candidates) against its full logits [rows, cols, vocab]."""
    ids, vals = candidates  # [rows, users, chips, K]
    rows, cols = model.rows, model.cols
    # ids are global vocabulary ids and logits_host spans the whole vocabulary: gather at the ids as they are.
    gathered = logits_host.reshape(rows, cols, 1, -1).expand(-1, -1, cols, -1).gather(-1, ids)
    assert torch.equal(vals, gathered), f"{what}: candidate values differ from the logits at their ids"
    k, uncovered = MAX_CANDIDATE_TOP_K, 0
    for r in range(rows):
        for c in range(cols):
            m_ids, m_vals = merge_candidates(ids[r, c].reshape(-1), vals[r, c].reshape(-1))
            if not candidates_cover(vals[r, c], m_vals[k - 1]):
                uncovered += 1
                continue
            top = torch.argsort(logits_host[r, c], descending=True, stable=True)[:k]  # equal values: lower id first
            assert torch.equal(m_ids[:k], top), f"{what}: user ({r}, {c}) top-{k} candidates differ from torch.topk"
    print(f"{what}: sampling candidates exact, top-{k} = torch.topk for every covered user, uncovered {uncovered}")


def _check_step(model, logits_host, idx, val, what, candidates=None):
    """logits_host [rows, cols, vocab] fp32 and the same step's device candidates."""
    if candidates is not None:
        _check_sampling_candidates(model, logits_host, candidates, what)
    rows, cols = model.rows, model.cols
    ids = model._greedy_host(idx, val)
    expected = logits_host.argmax(dim=-1)
    assert torch.equal(ids, expected), f"{what}: {int((ids != expected).sum())} of {ids.numel()} ids differ"
    _, cand_val = _candidates(model, idx, val)
    part_max = logits_host.reshape(rows, cols, cols, -1).amax(dim=-1)  # [rows, users, chips]
    assert torch.equal(cand_val.float(), part_max), f"{what}: candidate values differ from the parts' maxima"
    top2 = logits_host.topk(2, dim=-1).values
    ties = int((top2[..., 0] == top2[..., 1]).sum())
    print(f"{what}: {ids.numel()} ids equal to argmax, candidate values exact, exact ties {ties}")
    return expected


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_device_greedy_matches_argmax(mesh_device):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=MAX_SEQ_LEN)
    args.moe_num_experts = N_EXPERTS
    cfg = ref.text_config(num_experts=N_EXPERTS, ngram_vocab_size_base=ref.TEST_NGRAM_VOCAB_BASE)
    hf_model = ref.causal_lm(cfg, N_LAYERS)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        StateDictCheckpoint(ref.state_dict(hf_model)),
        n_layers=N_LAYERS,
        text_config=cfg,
        slot_users=True,
    )
    model.strict_warm_keys = True
    rows, cols = model.rows, model.cols
    assert model.vocab == cfg.vocab_size
    g = torch.Generator().manual_seed(3)
    out = model.prefill_slots({s: torch.randint(0, cfg.vocab_size, (PROMPT,), generator=g) for s in range(rows * cols)})
    tokens = torch.stack([out[s].argmax() for s in range(rows * cols)]).reshape(rows, cols)
    active = torch.ones(rows, cols, dtype=torch.bool)

    # Eager: the greedy readback against the logits readback of the same step's outputs.
    for step in range(STEPS):
        width = model.decode_width(active)
        model.ensure_warm({("decode", width)})
        inputs = model.decode_inputs(tokens, active, width=width)
        try:
            outputs = model.decode_slots_device(inputs)
        finally:
            inputs.free()
        logits, idx, val, logits_rm = outputs
        candidates = model.sampling_candidates(logits)  # the first call compiles them (no trace yet)
        logits_host = model._logits_compose(model.decode_logits_read(logits_rm))  # untilized in the step
        assert torch.equal(
            logits_host, _logits_reference(model, logits)
        ), f"eager step {step}: logits read-back changed"
        tokens = _check_step(model, logits_host, idx, val, f"eager step {step}", candidates)
        for t in outputs:
            ttnn.deallocate(t)
        model.slots.position[active] += 1

    # decode_slots(greedy=True) continues the same sequences.
    ids = model.decode_slots(tokens, active, greedy=True)
    assert ids.shape == (rows, cols) and ids.dtype == torch.long
    tokens = ids

    # Traced: one replay per step, both readbacks of its outputs; then decode(greedy=True) on the same trace.
    traced = SlotDecodeTrace(model)
    try:
        for step in range(STEPS):
            width = model.decode_width(active)  # the step's trace (decode moves the positions on)
            logits_host = traced.decode(tokens, active)  # captures on the first step
            _, _, (logits, idx, val, _) = traced.traces[width]
            # On demand from the replay's logits, before the next replay (strict_warm_keys: no new programs here).
            candidates = model.sampling_candidates(logits)
            # The read-back (untilized on device, parts concatenated with torch) against the old host composition.
            old_way = _logits_reference(model, logits)
            assert torch.equal(logits_host, old_way), f"traced step {step}: logits read-back changed"
            tokens = _check_step(model, logits_host, idx, val, f"traced step {step}", candidates)
        captures = traced.events()["captures"]
        greedy_ids = traced.decode(tokens, active, greedy=True)
        assert greedy_ids.shape == (rows, cols)
        assert traced.events()["captures"] == captures, "greedy readback must replay the same trace"
    finally:
        traced.release()
