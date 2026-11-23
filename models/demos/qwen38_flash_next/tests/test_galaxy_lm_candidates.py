# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-115 2A on the Galaxy: the sampling candidates from one program pair on the LM head's logits
(tt/lm_head_topk.py LMCandidatesOp) instead of today's chain (Qwen38FlashNextModel._candidates_device: typecast,
pad, bf16 top-64, typecast, untilize, gather; run on demand, eagerly, after a sampled step's replay), and what the
sampling path costs today.

test_candidate_program_matches_topk: fp32 logits [1, 1, 4, 62,080] per chip (random, distinct per chip, planted ties:
  many equal maxima, -0 / +0, ties at the 64th place): ids == torch's stable top-64 of each chip's part, values the
  logits' own bits, greedy (index, value) == _greedy_device's; today's chain on the same logits: its candidates are
  among the program's for every user it covers (candidates_cover).
test_candidate_program_replays_in_a_trace: captured once, replayed on new logits written in place: still exact, no
  program compiled after the capture.
test_candidate_cost_op_level: per call, real shapes, 32 chips: today's chain and the program, eager (as sampled steps
  run them now: ops + the host read of _candidates_host) and traced (device time); also today's greedy ops
  (_greedy_device: untilize, argmax, gather) traced against the program (which also gives the greedy pair).
test_sampled_step_cost: the bounded 4-layer stack, 32 users, traced decode: ms per step of greedy decode, of sampled
  decode with the checkpoint's generation_config (T 1.0, top_k 20, top_p 0.95: what serving runs, the AIPerf driver
  sends no sampling parameters) on today's chain, and on the program (the model's _candidates_device swapped in the
  test only). Same step outputs -> same merged candidates.
test_wired_fused_candidates_match_the_old_chain: the switch wired into the model, on vs off on the same replays.
Hardware only. The first four ran on the Galaxy 2026-11-18.
"""

import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.lm_head_topk import LMCandidatesOp
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.sampling import (
    CANDIDATES_PER_CHIP,
    MAX_CANDIDATE_TOP_K,
    SlotRequest,
    TokenSampler,
    UserParams,
    candidates_cover,
    merge_candidates,
    sample_step,
)
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.weight_mapping import StateDictCheckpoint

VOCAB = 248_320
USERS = 4
K = CANDIDATES_PER_CHIP
REPS = 20
# The checkpoint's generation_config.json, which vLLM applies when a request sets no sampling parameters.
SERVING_PARAMS = UserParams(temperature=1.0, top_k=20, top_p=0.95)


def _host_logits(rows, cols, seed):
    """[rows, cols, USERS, part] fp32: chip (r, c)'s logits, with planted ties."""
    part = VOCAB // cols
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, USERS, part, generator=g) * 3
    x[:, :, 0, torch.randperm(part, generator=g)[:100]] = 20.0  # more equal maxima than K
    x[:, :, 1] = -x[:, :, 1].abs() - 1
    x[:, :, 1, part - 1], x[:, :, 1, part // 2] = 0.0, -0.0
    kth = torch.sort(x[:, :, 2], dim=-1, descending=True).values[..., K - 1 : K]
    x[:, :, 2, :50] = kth  # ties at the K-th place
    return x


def _to_device(mesh, x, tensor=None):
    """Host logits -> fp32 TILE DRAM [1, 1, USERS, part] per chip (written into tensor when given)."""
    rows, cols = mesh.shape
    host = ttnn.from_torch(
        x.reshape(rows * cols, 1, USERS, -1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
    )
    if tensor is None:
        return ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.copy_host_to_device_tensor(host, tensor)
    return tensor


def _chips(t):
    """[chip][...] host copies (mesh row-major order)."""
    return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]


def _check(x, outs, what):
    idx, val, gidx, gval = (_chips(t) for t in outs)
    rows, cols = x.shape[:2]
    for d in range(rows * cols):
        logits = x[d // cols, d % cols]
        want = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :K]
        got = idx[d].reshape(USERS, K).to(torch.int64) & 0xFFFFFFFF
        assert torch.equal(got, want), f"{what}: chip {d} candidate ids"
        bits = val[d].reshape(USERS, K).float().view(torch.int32)
        assert torch.equal(bits, logits.gather(1, want).view(torch.int32)), f"{what}: chip {d} values"
        assert torch.equal(gidx[d].reshape(USERS).to(torch.int64), want[:, 0]), f"{what}: chip {d} greedy index"
        assert torch.equal(gval[d].reshape(USERS).float().view(torch.int32), bits[:, 0]), f"{what}: chip {d} greedy"
    print(f"{what}: {rows * cols} chips x {USERS} users exact")


def _greedy_ops(logits):
    """Today's _greedy_device on these logits (it needs only _logits_row_major from the model)."""
    fake = SimpleNamespace(
        _logits_row_major=lambda t: ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    )
    return Qwen38FlashNextModel._greedy_device(fake, logits)


def _candidate_ops(logits, logits_rm):
    """Today's _candidates_device chain (the switch off; it uses nothing else of the model)."""
    return Qwen38FlashNextModel._candidates_device(SimpleNamespace(fused_candidates=False), logits, logits_rm)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_candidate_program_matches_topk(mesh_device):
    rows, cols = mesh_device.shape
    x = _host_logits(rows, cols, 0)
    logits = _to_device(mesh_device, x)
    op = LMCandidatesOp(mesh_device, USERS, VOCAB // cols, K)
    outs = op(logits)
    _check(x, outs, "program")
    # today's greedy and candidates on the same logits
    g_idx, g_val, rm = _greedy_ops(logits)
    for d, (i, v) in enumerate(zip(_chips(g_idx), _chips(g_val))):
        assert torch.equal(i.reshape(USERS).long(), _chips(outs[2])[d].reshape(USERS).long()), f"chip {d}: greedy"
        assert torch.equal(v.reshape(USERS).view(torch.int32), _chips(outs[3])[d].reshape(USERS).view(torch.int32))
    c_idx, c_val = _candidate_ops(logits, rm)
    covered = agree = 0
    new_idx = _chips(outs[0])
    k = MAX_CANDIDATE_TOP_K
    for d, (i, v) in enumerate(zip(_chips(c_idx), _chips(c_val))):
        for u in range(USERS):
            ids = i.reshape(USERS, K)[u].long() & 0xFFFFFFFF
            vals = v.reshape(USERS, K)[u].float()
            top_old = ids[torch.argsort(vals, descending=True, stable=True)]
            # equal values: the lower id first, as the program orders them
            o_ids, o_vals = merge_candidates(ids, vals)
            if not candidates_cover(vals[None], o_vals[k - 1]):
                continue  # today's chain would read the full logits for this user
            covered += 1
            new = new_idx[d].reshape(USERS, K)[u].long() & 0xFFFFFFFF
            agree += torch.equal(o_ids[:k], new[:k])
            assert len(set(top_old.tolist())) == K
    print(f"top-{k}: today's chain == program for {agree} of the {covered} users today's chain covers")
    assert agree == covered, "the program's top-32 differs from today's chain on a covered user"
    for t in (*outs, g_idx, g_val, rm, c_idx, c_val, logits):
        ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_candidate_program_replays_in_a_trace(mesh_device):
    rows, cols = mesh_device.shape
    logits = _to_device(mesh_device, _host_logits(rows, cols, 1))
    op = LMCandidatesOp(mesh_device, USERS, VOCAB // cols, K)
    for t in op(logits):  # compile before the capture
        ttnn.deallocate(t)
    programs = mesh_device.num_program_cache_entries()
    trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    outs = op(logits)
    ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)
    try:
        for seed in (2, 3):
            x = _host_logits(rows, cols, seed)
            _to_device(mesh_device, x, logits)
            ttnn.execute_trace(mesh_device, trace_id, cq_id=0, blocking=True)
            _check(x, outs, f"replay {seed}")
        assert mesh_device.num_program_cache_entries() == programs, "a program compiled after the capture"
    finally:
        ttnn.release_trace(mesh_device, trace_id)
        ttnn.deallocate(logits)


def _eager_ms(mesh, fn, reps=REPS):
    fn()
    times = []
    for _ in range(reps):
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        fn()
        ttnn.synchronize_device(mesh)
        times.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(times)


def _traced_ms(mesh, body, reps=REPS):
    body()
    ttnn.synchronize_device(mesh)
    trace_id = ttnn.begin_trace_capture(mesh, cq_id=0)
    body()
    ttnn.end_trace_capture(mesh, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(reps):
            ttnn.execute_trace(mesh, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        return 1e3 * (time.perf_counter() - t0) / reps
    finally:
        ttnn.release_trace(mesh, trace_id)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
@pytest.mark.parametrize("variant", ["today", "program"])
def test_candidate_cost_op_level(mesh_device, variant):
    """today: only the current ops (the baseline, measured before the new kernels run at all); program: both."""
    rows, cols = mesh_device.shape
    logits = _to_device(mesh_device, _host_logits(rows, cols, 4))
    rm = ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    op = LMCandidatesOp(mesh_device, USERS, VOCAB // cols, K)
    compose = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 3))

    def read(idx, val):  # _candidates_host's read-back
        ttnn.to_torch(idx, mesh_composer=compose), ttnn.to_torch(val, mesh_composer=compose)

    def free(ts):
        for t in ts:
            ttnn.deallocate(t)

    def chain():
        idx, val = _candidate_ops(logits, rm)
        free((idx, val))

    def chain_read():
        idx, val = _candidate_ops(logits, rm)
        read(idx, val)
        free((idx, val))

    def program():
        free(op(logits))

    def program_read():
        outs = op(logits)
        read(outs[0], outs[1])
        free(outs)

    def greedy_ops():
        free(_greedy_ops(logits))

    runs = [
        ("chain_eager_with_read_ms", _eager_ms, chain_read),
        ("chain_traced_ms", _traced_ms, chain),
        ("greedy_ops_traced_ms", _traced_ms, greedy_ops),
    ]
    if variant == "program":
        runs += [("program_eager_with_read_ms", _eager_ms, program_read), ("program_traced_ms", _traced_ms, program)]
    r = {}
    for name, how, fn in runs:  # printed one by one: a later failure keeps the earlier numbers in the log
        r[name] = how(mesh_device, fn)
        print(f"candidate cost per call (32 chips, 4 users x 62,080), {name}: {r[name]:.3f}")
    free((rm, logits))
    if variant == "program":
        assert r["program_traced_ms"] < r["chain_traced_ms"], r


N_EXPERTS, N_LAYERS, MAX_SEQ_LEN, PROMPT, STEPS = 64, 4, 1024, 64, 16


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("variant", ["today", "program"])
def test_sampled_step_cost(mesh_device, monkeypatch, variant):
    """today: greedy and sampled decode on the current ops only (the baseline); program: also the program, compared
    with the chain on one eager step first."""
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
    rows, cols = model.rows, model.cols
    g = torch.Generator().manual_seed(3)
    out = model.prefill_slots({s: torch.randint(0, cfg.vocab_size, (PROMPT,), generator=g) for s in range(rows * cols)})
    tokens = torch.stack([out[s].argmax() for s in range(rows * cols)]).reshape(rows, cols)
    active = torch.ones(rows, cols, dtype=torch.bool)
    op = LMCandidatesOp(mesh_device, cols, model.vocab // cols, K)
    model.fused_candidates = (
        False  # the wired switch off: _candidates_device is today's chain; the test swaps the op in
    )
    chain = model._candidates_device

    def program(logits, logits_rm):
        idx, val, gidx, gval = op(logits)
        ttnn.deallocate(gidx)
        ttnn.deallocate(gval)
        return idx, val

    # Compile the candidate path(s) before any trace (an eager step), and compare them on the same step.
    outputs = model.decode_slots_outputs(tokens, active)
    old = outputs.candidates()
    if variant == "program":
        monkeypatch.setattr(model, "_candidates_device", program)
        new = outputs.candidates()
        monkeypatch.setattr(model, "_candidates_device", chain)
        agree = 0
        for r in range(rows):
            for c in range(cols):
                o_ids, _ = merge_candidates(old[0][r, c].reshape(-1), old[1][r, c].reshape(-1))
                n_ids, _ = merge_candidates(new[0][r, c].reshape(-1), new[1][r, c].reshape(-1))
                agree += torch.equal(o_ids[:MAX_CANDIDATE_TOP_K], n_ids[:MAX_CANDIDATE_TOP_K])
        print(f"merged top-{MAX_CANDIDATE_TOP_K}: today's chain == program for {agree} of {rows * cols} users")
    outputs.close()

    requests = {(r, c): SlotRequest(slot=r * cols + c, params=SERVING_PARAMS) for r in range(rows) for c in range(cols)}
    greedy_requests = {k: SlotRequest(slot=v.slot, params=UserParams()) for k, v in requests.items()}
    traced = SlotDecodeTrace(model)
    results = {}
    try:
        variants = [("greedy", greedy_requests, chain), ("sampled_today", requests, chain)]
        if variant == "program":
            variants += [("sampled_program", requests, program), ("sampled_today_again", requests, chain)]
        for name, reqs, candidates in variants:
            monkeypatch.setattr(model, "_candidates_device", candidates)
            sampler = TokenSampler(model.vocab, seed=0)
            times = []
            for step in range(STEPS):
                t0 = time.perf_counter()
                outputs = traced.decode_outputs(tokens, active)
                picked, _ = sample_step(outputs, reqs, sampler)
                times.append(1e3 * (time.perf_counter() - t0))
                tokens = torch.tensor([[picked[(r, c)] for c in range(cols)] for r in range(rows)])
            results[name] = statistics.median(times[2:])
            print(f"{name}: {results[name]:.2f} ms/step (median of {STEPS - 2}), paths {dict(sampler.path_counts)}")
    finally:
        traced.release()
    print("sampled-step cost:", {k: round(v, 2) for k, v in results.items()})
    print(f"today's sampling path: +{results['sampled_today'] - results['greedy']:.2f} ms/step over greedy")
    if variant == "program":
        print(f"with the program: +{results['sampled_program'] - results['greedy']:.2f} ms/step over greedy")


WIRED_STEPS = 24


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_wired_fused_candidates_match_the_old_chain(mesh_device):
    """The switch wired into the model (Qwen38FlashNextModel.fused_candidates, QWEN38_FUSED_CANDIDATES): the 4-layer
    stack, 32 users, traced decode sampled with the serving parameters; every step's candidates are read on the same
    replay outputs with the switch off (the old chain) and on (the programs), each drawn by its own sampler with the
    same seed. Both paths were warmed before the capture, so neither compiles after it (sampling_candidates checks).
    Covered users (candidates_cover of the old chain): the merged top-32 ids and values are identical; the tokens are
    identical whenever both samplers took the same paths (a bf16 tie that sends one user to the full logits in one
    path only changes that user's draw)."""
    model = _stack(mesh_device)
    rows, cols = model.rows, model.cols
    tokens, active = _prefill(model)
    # an eager step reads the candidates in both modes: both compile before any trace
    outputs = model.decode_slots_outputs(tokens, active)
    for on in (False, True):
        model.fused_candidates = on
        outputs.candidates()
    outputs.close()
    requests = {(r, c): SlotRequest(slot=r * cols + c, params=SERVING_PARAMS) for r in range(rows) for c in range(cols)}
    samplers = {on: TokenSampler(model.vocab, seed=7) for on in (False, True)}
    traced = SlotDecodeTrace(model)
    k = MAX_CANDIDATE_TOP_K
    same_top = covered = same_tokens = differing_steps = 0
    try:
        for step in range(WIRED_STEPS):
            outputs = traced.decode_outputs(tokens, active)
            cands, picked, paths = {}, {}, {}
            for on in (False, True):
                model.fused_candidates = on
                before = dict(samplers[on].path_counts)
                cands[on] = outputs.candidates()
                picked[on], _ = sample_step(outputs, requests, samplers[on])
                paths[on] = {p: n - before.get(p, 0) for p, n in samplers[on].path_counts.items()}
            for r in range(rows):
                for c in range(cols):
                    o_ids, o_vals = merge_candidates(
                        cands[False][0][r, c].reshape(-1), cands[False][1][r, c].reshape(-1)
                    )
                    n_ids, n_vals = merge_candidates(cands[True][0][r, c].reshape(-1), cands[True][1][r, c].reshape(-1))
                    if not candidates_cover(cands[False][1][r, c], o_vals[k - 1]):
                        continue
                    covered += 1
                    same = torch.equal(o_ids[:k], n_ids[:k]) and torch.equal(o_vals[:k], n_vals[:k])
                    same_top += same
                    assert same, f"step {step} user ({r}, {c}): merged top-{k} differs between the paths"
            equal = sum(picked[False][key] == picked[True][key] for key in requests)
            same_tokens += equal
            if paths[False] == paths[True]:
                assert equal == len(
                    requests
                ), f"step {step}: same paths {paths[True]}, {len(requests) - equal} tokens differ"
            else:
                differing_steps += 1
                print(
                    f"step {step}: paths off {paths[False]} vs on {paths[True]}, {len(requests) - equal} tokens differ"
                )
            tokens = torch.tensor([[picked[True][(r, c)] for c in range(cols)] for r in range(rows)])
    finally:
        traced.release()
        model.fused_candidates = True
    print(
        f"wired: {same_top} of {covered} covered user-steps with the same top-{k}; tokens equal "
        f"{same_tokens} of {WIRED_STEPS * rows * cols}; steps with different sampler paths {differing_steps}"
    )


def _stack(mesh_device):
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
    model.cfg_vocab = cfg.vocab_size
    return model


def _prefill(model):
    rows, cols = model.rows, model.cols
    g = torch.Generator().manual_seed(3)
    out = model.prefill_slots(
        {s: torch.randint(0, model.cfg_vocab, (PROMPT,), generator=g) for s in range(rows * cols)}
    )
    tokens = torch.stack([out[s].argmax() for s in range(rows * cols)]).reshape(rows, cols)
    return tokens, torch.ones(rows, cols, dtype=torch.bool)
