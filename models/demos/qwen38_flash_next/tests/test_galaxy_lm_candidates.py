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
test_candidate_program_ranks_nan_last: logits with planted NaNs (both signs, several payloads, in every scan core's
  range, a mostly-NaN user, a user all NaN on some chips only): every NaN after every other logit, ties by the lower
  index (tt/lm_head_topk.py order_key; the host test test_lm_head_topk.py checks the same rule on the emulation).
test_wired_fused_candidates_match_the_old_chain: the switch wired into the model, on vs off on the same replays,
  compared per user (compare_modes).
test_fused_candidates_serving_48_layers (opt-in, QWEN38_REAL_WEIGHTS=1): the switch on vs off through the checkpoint's
  48 layers in the serving form: traced decode, mixed greedy and sampled users, 1, 8 and 32 active slots, and users
  resumed from prefix-cache snapshots (compare_modes).
Hardware only. The first four ran on the Galaxy 2026-11-18.
"""

import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.fused_candidates_compare import ModeComparison, compare_modes, step_requests
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_lm_head_topk import nan_last_order, with_nans
from models.demos.qwen38_flash_next.tt.lm_head_topk import LMCandidatesOp
from models.demos.qwen38_flash_next.tt.model import SLOT_PREFILL_CHUNK_TOKENS, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.sampling import (
    CANDIDATES_PER_CHIP,
    MAX_CANDIDATE_TOP_K,
    PATH_CANDIDATES,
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


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(1800)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_candidate_program_ranks_nan_last(mesh_device):
    """Planted NaNs per chip (test_lm_head_topk.with_nans: positive NaNs in every scan core's range and at index 0,
    negative NaNs next to -inf, a mostly-NaN user, user 3 all NaN on the even columns' chips and valid on the odd ones):
    each chip's ids are the NaN-last order's (an independent sort), the values the logits' own bits, the greedy pair the
    first candidate; merged over each mesh row as the sampler does, no NaN comes before a valid logit of another chip.
    The reference is the logits as the device holds them (read back), so a NaN payload changed by the host transfer
    does not count against the programs."""
    rows, cols = mesh_device.shape
    part = VOCAB // cols
    x = torch.empty(rows, cols, USERS, part)
    for r in range(rows):
        for c in range(cols):
            x[r, c] = with_nans(part, 100 + r * cols + c)
            if c % 2:
                x[r, c, 3] = torch.randn(part, generator=torch.Generator().manual_seed(r * cols + c))
    logits = _to_device(mesh_device, x)
    held = torch.stack([t.reshape(USERS, part) for t in _chips(logits)]).reshape(rows, cols, USERS, part)
    op = LMCandidatesOp(mesh_device, USERS, part, K)
    outs = op(logits)
    idx, val, gidx, gval = (_chips(t) for t in outs)
    k = MAX_CANDIDATE_TOP_K
    for d in range(rows * cols):
        r, c = divmod(d, cols)
        got = idx[d].reshape(USERS, K).to(torch.int64) & 0xFFFFFFFF
        bits = val[d].reshape(USERS, K).float().view(torch.int32)
        for u in range(USERS):
            want = nan_last_order(held[r, c, u])[:K]
            assert torch.equal(got[u], want), f"chip {d} user {u}: candidate ids"
            assert torch.equal(bits[u], held[r, c, u, want].view(torch.int32)), f"chip {d} user {u}: values"
        assert torch.equal(gidx[d].reshape(USERS).to(torch.int64), got[:, 0]), f"chip {d}: greedy index"
        assert torch.equal(gval[d].reshape(USERS).float().view(torch.int32), bits[:, 0]), f"chip {d}: greedy value"
    for r in range(rows):
        full = held[r].permute(1, 0, 2).reshape(USERS, -1)  # [users, vocab]: chip c's part at ids c * part ..
        for u in range(USERS):
            ids = torch.cat(
                [(idx[r * cols + c].reshape(USERS, K)[u].long() & 0xFFFFFFFF) + c * part for c in range(cols)]
            )
            vals = torch.cat([val[r * cols + c].reshape(USERS, K)[u].float() for c in range(cols)])
            m_ids, _ = merge_candidates(ids, vals)
            assert torch.equal(m_ids[:k], nan_last_order(full[u])[:k]), f"row {r} user {u}: merged top-{k}"
    print(f"NaN logits: {rows * cols} chips x {USERS} users, NaN last on every chip and in every row merge")
    for t in (*outs, logits):
        ttnn.deallocate(t)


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


def _warm_both_modes(model, tokens, active):
    """An eager step that reads the candidates in both modes, so both compile before any trace is captured -> the
    step's greedy tokens [rows, cols]."""
    outputs = model.decode_slots_outputs(tokens, active)
    try:
        for on in (False, True):
            model.fused_candidates = on
            outputs.candidates()
        return outputs.greedy()
    finally:
        model.fused_candidates = True
        outputs.close()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_wired_fused_candidates_match_the_old_chain(mesh_device):
    """The switch wired into the model (Qwen38FlashNextModel.fused_candidates, QWEN38_FUSED_CANDIDATES): the 4-layer
    stack, 32 users, traced decode sampled with the serving parameters (each request seeded per step); every step's
    candidates are read on the same replay outputs with the switch off (the old chain) and on (the programs) and
    compared per user (compare_modes). Both paths were warmed before the capture, so neither compiles after it
    (sampling_candidates checks)."""
    model = _stack(mesh_device)
    rows, cols = model.rows, model.cols
    tokens, active = _prefill(model)
    tokens = _warm_both_modes(model, tokens, active)
    params = {(r, c): (r * cols + c, SERVING_PARAMS) for r in range(rows) for c in range(cols)}
    stats = ModeComparison()
    traced = SlotDecodeTrace(model)
    try:
        for step in range(WIRED_STEPS):
            outputs = traced.decode_outputs(tokens, active)
            picked = compare_modes(model, outputs, step_requests(params, step, rows * cols), f"step {step}", stats)
            tokens = torch.tensor([[picked[(r, c)] for c in range(cols)] for r in range(rows)])
    finally:
        traced.release()
    stats.report("wired")


# The 48-layer serving check (test_fused_candidates_serving_48_layers).
SERVING_TEXT = Path(__file__).resolve().parents[2] / "blackhole/qwen36/demo/sample_prompts/input_data_long_4k.json"
# Room for the prompts and every decode step, below the 2048-token QSA budget (dense attention throughout).
SERVING_MAX_SEQ_LEN = 2 * SLOT_PREFILL_CHUNK_TOKENS
SERVING_SNAPSHOTS = 2  # prefix-cache snapshots per chip
SNAPSHOT_AT = SLOT_PREFILL_CHUNK_TOKENS  # a snapshot position: a multiple of the model's prefill_chunk
# Prompt lengths by slot % 4: one past the snapshot position, two shorter ones and one below a prefill pass.
PROMPT_LENS = (SNAPSHOT_AT + 76, 640, 257, 130)
RESUME_SLOTS = (0, 12, 20)  # long-prompt slots (slot % 4 == 0) whose users are replaced by resumed ones
RESUME_TAIL = 160  # new tokens after the shared prefix of a resumed prompt
SERVING_STEPS = 8  # decode steps per phase


def _active_sets(rows, cols):
    """The active-slot counts checked: one slot; one per mesh row, a different column on each; every slot."""
    return {
        "1 active": [rows * cols // 2 + 1],
        f"{rows} active": [r * cols + r % cols for r in range(rows)],
        f"{rows * cols} active": list(range(rows * cols)),
    }


def _serving_params(slot):
    """Mixed users: even slots greedy, odd slots sampled with the checkpoint's generation_config."""
    return UserParams() if slot % 2 == 0 else SERVING_PARAMS


def _text_ids(tokenizer):
    return tokenizer(json.loads(SERVING_TEXT.read_text())[0]["prompt"], return_tensors="pt").input_ids[0]


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(4 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="the 48-layer model: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_fused_candidates_serving_48_layers(mesh_device):
    """The fused candidates (QWEN38_FUSED_CANDIDATES, on by default) against the old chain through the checkpoint's
    layers (QWEN38_N_LAYERS, default all 48) in the serving form: one user per chip, prefix caching on, every prefill
    variant warmed before the decode traces (warm_up_prefill; a program compiled after the capture fails), traced
    decode. Users of mixed prompt lengths, even slots greedy and odd slots sampled (T 1.0, top_k 20, top_p 0.95, seeded
    per step). Phases of SERVING_STEPS traced steps:
    1. 1, 8 and 32 active slots (the others keep their position);
    2. three users replaced by new ones whose prompts share the old prompts' first SNAPSHOT_AT tokens: they resume from
       the prefix-cache snapshots (plan_prefix_resume), then all 32 users decode.
    Every step is read in both modes on the same replay and compared per user (compare_modes): candidate sets, paths,
    tokens, fallbacks against the full fp32 logits. The tokens fed back are the "on" run's."""
    from transformers import AutoTokenizer

    n_layers = int(os.environ["QWEN38_N_LAYERS"]) if os.environ.get("QWEN38_N_LAYERS") else None
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=SERVING_MAX_SEQ_LEN)
    model = Qwen38FlashNextModel(
        mesh_device,
        args,
        args.checkpoint(),
        n_layers=n_layers,
        cache_dir=args.weight_cache_path(),
        slot_users=True,
        prefix_snapshots=SERVING_SNAPSHOTS,
    )
    assert model.fused_candidates, "QWEN38_FUSED_CANDIDATES is off: the default is on"
    chunk = model.prefill_chunk
    assert SNAPSHOT_AT % chunk == 0, f"snapshot position {SNAPSHOT_AT} is not a multiple of prefill_chunk {chunk}"
    rows, cols = model.rows, model.cols
    n_slots = rows * cols
    model.warm_up_prefill()  # every prefill variant and the snapshot programs, before any user and any capture

    ids = _text_ids(AutoTokenizer.from_pretrained(os.environ["HF_MODEL"]))
    longest = max(PROMPT_LENS) + RESUME_TAIL
    stride = (ids.numel() - longest) // (n_slots - 1)
    assert stride > 0, f"sample text has {ids.numel()} tokens, too short for {n_slots} prompts of up to {longest}"
    prompts = {s: ids[s * stride : s * stride + PROMPT_LENS[s % len(PROMPT_LENS)]] for s in range(n_slots)}
    assert all(prompts[s].numel() > SNAPSHOT_AT for s in RESUME_SLOTS), "a resumed slot's prompt has no snapshot"
    out = model.prefill_slots(prompts, save_at={s: [SNAPSHOT_AT] for s in RESUME_SLOTS})
    next_token = {s: int(out[s].argmax()) for s in range(n_slots)}

    def grid(slots):
        tokens = torch.zeros(rows, cols, dtype=torch.long)
        active = torch.zeros(rows, cols, dtype=torch.bool)
        for s in slots:
            tokens[divmod(s, cols)] = next_token[s]
            active[divmod(s, cols)] = True
        return tokens, active

    everyone = list(range(n_slots))
    greedy = _warm_both_modes(model, *grid(everyone))
    next_token = {s: int(greedy[divmod(s, cols)]) for s in everyone}

    traced = SlotDecodeTrace(model)
    stats = ModeComparison()
    step = 0

    def decode_phase(slots, what):
        nonlocal step
        params = {divmod(s, cols): (s, _serving_params(s)) for s in slots}
        for _ in range(SERVING_STEPS):
            outputs = traced.decode_outputs(*grid(slots))
            picked = compare_modes(model, outputs, step_requests(params, step, n_slots), f"{what} step {step}", stats)
            for s in slots:
                next_token[s] = picked[divmod(s, cols)]
            step += 1

    try:
        # 1. Active-slot counts.
        for what, slots in _active_sets(rows, cols).items():
            decode_phase(slots, what)
        # 2. Prefix-cache resume: new users with the old prompts' first SNAPSHOT_AT tokens.
        resumed, saves = {}, {}
        for i, s in enumerate(RESUME_SLOTS):
            model.slots.free(s)
            tail = ids[(i + 1) * RESUME_TAIL : (i + 2) * RESUME_TAIL]
            resumed[s] = torch.cat([prompts[s][:SNAPSHOT_AT], tail])
            plan = model.plan_prefix_resume(s, resumed[s], cached=SNAPSHOT_AT)
            assert plan.resume == SNAPSHOT_AT, f"slot {s}: resumes at {plan.resume}, not {SNAPSHOT_AT}"
            saves[s] = plan.saves
        out = model.prefill_slots(resumed, start=SNAPSHOT_AT, save_at=saves)
        for s in RESUME_SLOTS:
            next_token[s] = int(out[s].argmax())
        decode_phase(everyone, "after the resumes")
    finally:
        traced.release()
        model.fused_candidates = True
    stats.report("48-layer serving")
    assert stats.paths[True][PATH_CANDIDATES] > 0, "no sampled user took the candidates path: nothing compared"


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
