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
- with the device token feedback (the default, run_config QWEN38_DEVICE_TOKEN_FEEDBACK) the ids merged on device
  (_resolve_greedy_device, what greedy() reads) against the host merge, and, traced, the ids the step copied into the
  shared token-id tensor the next step embeds.
A user whose top two logits are exactly equal would be a tie; their count is printed. Random weights do not make
sure ties occur: test_device_greedy_ties plants them (exact ties and fp32 near ties that bf16 cannot tell apart, in a
part, across chips, on a part boundary) in synthetic logits and replays the greedy pick, the device merge with its copy
into a persistent token-id tensor, and the candidates in a trace.
Hardware only (sparse_sdpa).
"""

import os

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.model import (
    Qwen38FlashNextModel,
    greedy_merge_device_emulation,
    greedy_part_starts,
)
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


def _check_step(model, logits_host, idx, val, what, candidates=None, merged=()):
    """logits_host [rows, cols, vocab] fp32 and the same step's device candidates; merged: device tensors of greedy
    ids merged on device ([1, cols] per chip: the step's ids output, the shared token ids it was copied into)."""
    if candidates is not None:
        _check_sampling_candidates(model, logits_host, candidates, what)
    rows, cols = model.rows, model.cols
    ids = model._greedy_host(idx, val)
    expected = logits_host.argmax(dim=-1)
    assert torch.equal(ids, expected), f"{what}: {int((ids != expected).sum())} of {ids.numel()} ids differ"
    for t in merged:
        got = model._greedy_ids_host(t)
        assert torch.equal(got, expected), f"{what}: device-merged ids differ at {(got != expected).nonzero().tolist()}"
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
        logits, idx, val, logits_rm = outputs[:4]
        merged = outputs[4:]  # the device-merged ids (device_token_feedback)
        assert len(merged) == int(model.device_token_feedback)
        candidates = model.sampling_candidates(logits, logits_rm)  # the first call compiles them (no trace yet)
        logits_host = model._logits_compose(model.decode_logits_read(logits_rm))  # untilized in the step
        assert torch.equal(
            logits_host, _logits_reference(model, logits)
        ), f"eager step {step}: logits read-back changed"
        tokens = _check_step(model, logits_host, idx, val, f"eager step {step}", candidates, merged)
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
            _, _, outputs = traced.traces[width]
            logits, idx, val, logits_rm = outputs[:4]
            # The merged ids output and the shared token ids the step copied them into (the next step's input).
            merged = (*outputs[4:], traced.token_ids.tensor) if model.device_token_feedback else ()
            # On demand from the replay's logits, before the next replay (strict_warm_keys: no new programs here).
            candidates = model.sampling_candidates(logits, logits_rm)
            # The read-back (untilized on device, parts concatenated with torch) against the old host composition.
            old_way = _logits_reference(model, logits)
            assert torch.equal(logits_host, old_way), f"traced step {step}: logits read-back changed"
            tokens = _check_step(model, logits_host, idx, val, f"traced step {step}", candidates, merged)
        captures = traced.events()["captures"]
        writes = traced.token_ids.writes
        greedy_ids = traced.decode(tokens, active, greedy=True)
        assert greedy_ids.shape == (rows, cols)
        if model.device_token_feedback:  # greedy() recorded the ids: a step fed them writes none
            again = traced.decode(greedy_ids, active, greedy=True)
            assert traced.token_ids.writes == writes + 1, "the step fed the device's own greedy ids wrote ids"
            assert again.shape == (rows, cols)
        assert traced.events()["captures"] == captures, "greedy readback must replay the same trace"
    finally:
        traced.release()


NEGATIVE_SHIFT = 100.0  # below every planted negative maximum (_plant_ties)


def _ulps(x, n):
    """x moved n fp32 ulps up."""
    for _ in range(n):
        x = torch.nextafter(x, torch.tensor(float("inf")))
    return x


def _plant_ties(full, part):
    """Plant tie and near-tie cases in full [rows, 1, users, vocab] (fp32), one per user, cycling through CASES ->
    the case name per user. A near tie is two fp32 values one ulp apart, so bf16 cannot tell them apart."""
    top = torch.tensor(30.0)
    up = torch.nextafter(top, torch.tensor(float("inf")))  # one fp32 ulp above
    up2 = torch.nextafter(up, torch.tensor(float("inf")))
    # Negative maxima (the user's other logits shifted far below, NEGATIVE_SHIFT): one ulp above -70 is closer to 0.
    low = torch.tensor(-70.0)
    low_up = torch.nextafter(low, torch.tensor(float("inf")))
    low_up2 = torch.nextafter(low_up, torch.tensor(float("inf")))
    cases = {
        "tie in a part": {100: top, 5000: top},  # lowest index wins
        "tie across chips": {2 * part + 7: top, 60000: top},
        "near tie in a part": {200: top, 300: up},  # the larger one wins although bf16-equal
        "near tie across chips": {10: up, 3 * part + 10: up2},
        "tie on a part boundary": {part - 1: top, part: top},
        "three-chip tie": {c * part + 42: top for c in (1, 2, 3)},
        "near tie, three chips": {part + 5: top, 2 * part + 5: up2, 3 * part + 5: up},
        # One ulp apart on different chips: the merge's all_gather must keep the fp32 bits (GREEDY_GATHER_COLS).
        "near tie, four chips": {c * part + 9: _ulps(top, (2, 0, 3, 1)[c]) for c in range(4)},  # chip 2 wins
        "near tie, lower chip higher": {part + 3: up, 2 * part + 3: top},
        "near tie on a part boundary": {part - 1: top, part: up},
        "negative near tie across chips": {11: low_up, 2 * part + 11: low_up2},
        "negative near tie, three chips": {part + 6: low, 2 * part + 6: low_up2, 3 * part + 6: low_up},
        # 64 bf16-equal candidates around the top: the bf16 top-k cannot order them; the fp32 values must be exact
        "near-tie run": {1000 + i: torch.nextafter(top - i * 1e-6, top) for i in range(64)},
        "random": {},
    }
    names = list(cases)
    rows, _, users, _ = full.shape
    planted = []
    for r in range(rows):
        for u in range(users):
            name = names[(r * users + u) % len(names)]
            if name.startswith("negative"):
                full[r, 0, u] -= NEGATIVE_SHIFT
            for i, v in cases[name].items():
                full[r, 0, u, i] = v
            planted.append(name)
    return planted


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.skipif(ON_SIMULATOR, reason="Galaxy only")
def test_device_greedy_ties(mesh_device):
    """Synthetic logits with planted ties and near ties (_plant_ties) through the decode step's greedy pick
    (_greedy_device) and sampling candidates (_candidates_device), captured in a trace and replayed: the greedy ids
    equal torch.argmax (lowest index among equal maxima, the larger of two fp32 values bf16 cannot tell apart, across
    chips and part boundaries), each chip's candidate value is its part's maximum bit for bit, and the sampling
    candidates are exact. No model weights: only the logits-side methods."""
    from types import SimpleNamespace

    rows, cols = mesh_device.shape
    vocab = 248320
    part = vocab // cols
    m = SimpleNamespace(mesh=mesh_device, rows=rows, cols=cols, vocab=vocab)
    m.args = SimpleNamespace(tp_axis=1)
    names = ("_logits_row_major", "_greedy_device", "_greedy_host", "_candidates_device", "_candidates_host")
    for name in names + ("_resolve_greedy_device", "_greedy_ids_host", "_row_values_host"):
        setattr(m, name, getattr(Qwen38FlashNextModel, name).__get__(m))
    m._greedy_part_starts = ttnn.from_torch(
        greedy_part_starts(cols, part),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    # The persistent token ids the merge feeds (as SlotDecodeTrace.token_ids), allocated before the capture; poisoned.
    token_ids = ttnn.from_torch(
        torch.full((rows, cols), 7, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, None)),
    )
    full = torch.randn(rows, 1, cols, vocab, generator=torch.Generator().manual_seed(5))
    planted = _plant_ties(full, part)
    logits = ttnn.from_torch(
        full,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, 3)),
    )

    def step():
        idx, val, rm = m._greedy_device(logits)
        ids = m._resolve_greedy_device(idx, val)
        ttnn.copy(ids, token_ids)
        return idx, val, rm, *m._candidates_device(logits, rm), ids

    for t in step():  # compile outside the trace
        ttnn.deallocate(t)
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = step()
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
        idx, val, _, c_idx, c_val, merged = outs
        logits_host = full.reshape(rows, cols, vocab)
        ids = m._greedy_host(idx, val)
        expected = logits_host.argmax(dim=-1)
        wrong = [(planted[k], int(ids.flatten()[k]), int(expected.flatten()[k])) for k in range(rows * cols)]
        wrong = [w for w in wrong if w[1] != w[2]]
        assert not wrong, f"greedy ids differ from torch.argmax (case, got, expected): {wrong}"
        for t, what in ((merged, "merged ids output"), (token_ids, "token ids the merge copied into")):
            got = m._greedy_ids_host(t)
            wrong = [(planted[k], int(got.flatten()[k]), int(expected.flatten()[k])) for k in range(rows * cols)]
            wrong = [w for w in wrong if w[1] != w[2]]
            assert not wrong, f"device merge, {what}: differs from torch.argmax (case, got, expected): {wrong}"
        c_idx_h, c_val_h = _candidates(m, idx, val)
        emulated = greedy_merge_device_emulation(c_idx_h, c_val_h.float(), part)
        assert torch.equal(emulated, expected), "the torch emulation of the device merge differs from torch.argmax"
        _, cand_val = _candidates(m, idx, val)
        part_max = logits_host.reshape(rows, cols, cols, part).amax(dim=-1)
        assert torch.equal(cand_val.float(), part_max), "candidate values differ from the parts' maxima"
        _check_sampling_candidates(m, logits_host, m._candidates_host(c_idx, c_val), "planted ties")
        print(f"planted ties: {rows * cols} users ({len(set(planted))} cases) equal to torch.argmax")
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        for t in outs:
            ttnn.deallocate(t)
        for t in (logits, token_ids, m._greedy_part_starts):
            ttnn.deallocate(t)
