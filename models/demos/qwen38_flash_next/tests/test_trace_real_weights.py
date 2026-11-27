# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Traced vs eager serving prefill with the real checkpoint (HF_MODEL, QWEN38_N_LAYERS layers, default 48), on the
Galaxy: the acceptance runs of the prefill traces (tt/split_trace.py) at the serving shapes. Opt-in:
QWEN38_REAL_WEIGHTS=1.

- test_traced_split_real_weights: the row split (prefill_slot_split) of one user, ISL QWEN38_TRACE_SPLIT_ISLS
  (default 4096, 8192, 32768).

First the serving startup (_startup: warm_up_prefill, then the decode trace of every QSA width), so that no program
compiles once a trace exists (Qwen38FlashNextModel.ensure_warm). Then per ISL, four prefills of the same prompts on one
model, each followed by QWEN38_TRACE_DECODE_STEPS teacher-forced decode steps of every user:
  A. tracing off, eager decode: the reference;
  B. tracing on, eager: the keys are warm, so the prompt runs eagerly and its keys are captured after it (logged per key:
     capture time and the trace region bytes the trace took). B vs A is the eager-vs-eager noise of the checkpoint;
  C. every step replays its trace, eager decode;
  D. every step replays, decode on decode traces (SlotDecodeTrace).
C and D are checked against A: the same greedy first token, last-token logits PCC >= PCC, and decode median PCC >= PCC
per user. Traced and eager are not bit-identical with the real checkpoint (the random-weight test test_split_trace checks
bit-exactness), so the B vs A numbers are printed next to them. B's and C's prefill times are the eager and traced TTFT
of the shape (host wall time of the call, logits on host).
Hardware only (sparse_sdpa).
"""

import os
import statistics
import time

import pytest
import torch

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tests.test_row_split_prefill import _text_tokens
from models.demos.qwen38_flash_next.tt.model import PREFILL_CHUNK, Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace

PCC = 0.99  # the ticket's bar for traced vs eager logits
N_LAYERS = int(os.environ.get("QWEN38_N_LAYERS", "48"))
DECODE_STEPS = int(os.environ.get("QWEN38_TRACE_DECODE_STEPS", "16"))
SPLIT_ISLS = [int(n) for n in os.environ.get("QWEN38_TRACE_SPLIT_ISLS", "4096,8192,32768").split(",")]
SPLIT_SLOT = 13  # chip (3, 1)
OTHER_SLOT = 6  # chip (1, 2): test_traced_split_replays_another_prompt replays here what SPLIT_SLOT captured
OTHER_ISL = int(os.environ.get("QWEN38_TRACE_OTHER_ISL", "4059"))  # same step keys as 4096, another prompt end
OTHER_OFFSET = 1009  # tokens into the shared text where the other prompt starts (another text than the first)


def _model(mesh_device, longest):
    """The checkpoint at HF_MODEL, one user per chip, room for the longest prompt and its decode steps."""
    max_seq_len = -(-(longest + DECODE_STEPS + 16 * PREFILL_CHUNK) // 1024) * 1024
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=max_seq_len)
    return Qwen38FlashNextModel(
        mesh_device, args, args.checkpoint(), n_layers=N_LAYERS, cache_dir=args.weight_cache_path(), slot_users=True
    )


def _decode(model, follow, step_fn):
    """Teacher-forced decode of the users {slot: tokens [DECODE_STEPS]} -> {slot: logits [DECODE_STEPS, vocab]}."""
    cols = model.cols
    active = torch.zeros(model.rows, cols, dtype=torch.bool)
    for s in follow:
        active[divmod(s, cols)] = True
    out = {s: [] for s in follow}
    for t in range(DECODE_STEPS):
        grid = torch.zeros(model.rows, cols, dtype=torch.long)
        for s, tokens in follow.items():
            grid[divmod(s, cols)] = int(tokens[t])
        logits = step_fn(grid, active)
        for s in follow:
            out[s].append(logits[divmod(s, cols)].to(torch.bfloat16))
    return {s: torch.stack(v) for s, v in out.items()}


def _compare(run, ref):
    """Two runs ({"last": {slot: logits}, "decode": {slot: logits}}) -> per-user (last PCC, same argmax, decode
    median PCC, decode top-1 agreement), and the worst of each over the users."""
    per_user = {}
    for s, last in ref["last"].items():
        d_ref, d_run = ref["decode"][s].float(), run["decode"][s].float()
        per_step = [pcc(d_run[t], d_ref[t]) for t in range(d_ref.shape[0])]
        per_user[s] = (
            pcc(run["last"][s].float(), last.float()),
            int(run["last"][s].argmax()) == int(last.argmax()),
            statistics.median(per_step),
            (d_run.argmax(-1) == d_ref.argmax(-1)).float().mean().item(),
        )
    worst = (
        min(u[0] for u in per_user.values()),
        all(u[1] for u in per_user.values()),
        min(u[2] for u in per_user.values()),
        min(u[3] for u in per_user.values()),
    )
    return per_user, worst


def _fmt(worst):
    last, same, median, top1 = worst
    return f"last-token PCC {last:.5f}, same argmax {same}, decode median PCC {median:.5f}, top-1 agreement {top1:.3f}"


def _capture_report(tracer, keys):
    lines = []
    for key in keys:
        stats = tracer.capture_stats.get(key)
        if stats is None:
            lines.append(f"    {key}: not captured")
            continue
        size = "n/a" if stats["trace_bytes"] is None else f"{stats['trace_bytes'] / 2**20:.1f} MiB"
        lines.append(f"    {key}: capture {stats['seconds']:.2f} s, trace {size}")
    return "\n".join(lines)


def _startup(model):
    """The serving startup (Qwen38FlashNextGenerator's): every prefill program variant (warm_up_prefill), then the decode
    trace of every QSA width, before any prefill trace -> the SlotDecodeTrace (the caller releases it)."""
    model.warm_up_prefill()
    decode_trace = SlotDecodeTrace(model)
    decode_trace.capture_all()
    return decode_trace


def _run_four(model, prefill, follow, tracer, set_tracing, n_keys, decode_trace):
    """Runs A-D (module docstring) of one shape -> {name: run}, with the tracer's events per run.
    prefill() -> {slot: last-token logits}; tracer: the model's tracer of this path; set_tracing(bool) turns the
    path's tracing on / off; decode_trace: _startup's."""
    tracer.max_traces = max(tracer.max_traces, n_keys)  # keep every key of the shape (the LRU cap would evict some)
    runs = {}
    for name, tracing, step_fn in (
        ("A", False, model.decode_slots),
        ("B", True, model.decode_slots),
        ("C", True, model.decode_slots),
        ("D", True, decode_trace.decode),
    ):
        set_tracing(tracing)
        before = tracer.events()
        t0 = time.perf_counter()
        last = prefill()
        seconds = time.perf_counter() - t0
        events = tracer.events()
        runs[name] = {
            "last": last,
            "decode": _decode(model, follow, step_fn),
            "seconds": seconds,
            "replays": events["replays"] - before["replays"],
            "failures": events["failures"] - before["failures"],
            "events": events,
        }
    return runs


def _check_runs(what, runs, n_keys, tracer, keys):
    _, noise = _compare(runs["B"], runs["A"])
    print(f"\n{what}: {len(keys)} key(s)")
    print(
        f"  prefill: A {runs['A']['seconds']:.2f} s (incl. compiles), eager {runs['B']['seconds']:.2f} s, "
        f"traced {runs['C']['seconds']:.2f} s / {runs['D']['seconds']:.2f} s"
    )
    print(f"  captures after B (trace region {TRACE_REGION_SIZE / 2**20:.0f} MiB):\n{_capture_report(tracer, keys)}")
    print(f"  B vs A (eager vs eager): {_fmt(noise)}")
    failures = []
    for name, decode in (("C", "eager decode"), ("D", "traced decode")):
        run = runs[name]
        per_user, worst = _compare(run, runs["A"])
        print(f"  {name} vs A (traced prefill, {decode}): {_fmt(worst)}; {run['replays']} replay(s), {run['events']}")
        if run["replays"] != n_keys:
            failures.append(f"{name}: {run['replays']} of {n_keys} steps replayed ({run['failures']} failed captures)")
        bad = {s: u for s, u in per_user.items() if u[0] < PCC or not u[1] or u[2] < PCC}
        if bad:
            failures.append(f"{name}: users below the bar (last PCC, same argmax, decode median, top-1): {bad}")
    assert not failures, f"{what}: " + "; ".join(failures)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(8 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_traced_split_real_weights(mesh_device):
    model = _model(mesh_device, max(SPLIT_ISLS))
    decode_trace = _startup(model)
    for n in SPLIT_ISLS:
        assert model.split_fits(n), f"{n} tokens do not take the row split (budget {model._qsa_budget()})"
        tokens = _text_tokens(n + DECODE_STEPS)
        prompt, follow = tokens[:n], {SPLIT_SLOT: tokens[n:]}
        plans = model._row_split_plan(n)
        keys = _split_trace_keys(model, plans)

        def set_tracing(on):
            model.trace_split = on

        runs = _run_four(
            model,
            lambda: {SPLIT_SLOT: model.prefill_slot_split(SPLIT_SLOT, prompt)},
            follow,
            model._split_tracer(),
            set_tracing,
            len(keys),
            decode_trace,
        )
        # One replay per step: the middle steps of one QSA width share a trace (RowSplitStep.key).
        _check_runs(f"row split ISL {n}, {N_LAYERS} layers", runs, len(plans), model.split_trace, keys)
    model.split_trace.release()
    decode_trace.release()


def _split_trace_keys(model, plans):
    """The distinct trace keys of a row-split plan, in step order (RowSplitStep.key: chunk, first, last, QSA shape)."""
    last = len(plans) - 1
    keys = [(p.chunk, i == 0, i == last, model._split_variant(p)) for i, p in enumerate(plans)]
    return list(dict.fromkeys(keys))


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(8 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.skipif(os.environ.get("QWEN38_REAL_WEIGHTS") != "1", reason="opt-in: QWEN38_REAL_WEIGHTS=1 (~360 GB)")
def test_traced_split_replays_another_prompt(mesh_device):
    """The traces captured by one prompt replay a DIFFERENT prompt correctly: another text, another length with the
    same step keys (another last row and last valid token), in another slot (another column), with decode of the
    first user between the two prompts. Reference: the second prompt eager, in its slot, with eager decode."""
    n = max(SPLIT_ISLS[0], OTHER_ISL)
    model = _model(mesh_device, n)
    decode_trace = _startup(model)
    text = _text_tokens(OTHER_OFFSET + OTHER_ISL + DECODE_STEPS + n + DECODE_STEPS)
    first, first_follow = text[: SPLIT_ISLS[0]], text[SPLIT_ISLS[0] : SPLIT_ISLS[0] + DECODE_STEPS]
    other = text[OTHER_OFFSET : OTHER_OFFSET + OTHER_ISL]
    other_follow = {OTHER_SLOT: text[OTHER_OFFSET + OTHER_ISL : OTHER_OFFSET + OTHER_ISL + DECODE_STEPS]}
    plans = model._row_split_plan(OTHER_ISL)
    keys = _split_trace_keys(model, plans)
    assert keys == _split_trace_keys(model, model._row_split_plan(len(first))), "the two prompts must share step keys"
    assert not torch.equal(first[: len(other)], other), "the two prompts must differ"
    tracer = model._split_tracer()
    tracer.max_traces = max(tracer.max_traces, len(keys))

    model.trace_split = False  # reference: the other prompt eagerly, in its own slot
    ref = {"last": {OTHER_SLOT: model.prefill_slot_split(OTHER_SLOT, other)}}
    ref["decode"] = _decode(model, other_follow, model.decode_slots)
    model.slots.free(OTHER_SLOT)

    model.trace_split = True
    model.prefill_slot_split(SPLIT_SLOT, first)  # eager (warm), then captures its keys
    captured = tracer.events()
    assert all(k in tracer.traces for k in keys), f"captured {list(tracer.traces)}, the plan needs {keys}"
    _decode(model, {SPLIT_SLOT: first_follow}, decode_trace.decode)  # decode between the two prompts
    model.slots.free(SPLIT_SLOT)

    t0 = time.perf_counter()
    run = {"last": {OTHER_SLOT: model.prefill_slot_split(OTHER_SLOT, other)}}
    seconds = time.perf_counter() - t0
    run["decode"] = _decode(model, other_follow, decode_trace.decode)
    events = tracer.events()
    replays = events["replays"] - captured["replays"]
    failures = events["failures"] - captured["failures"]
    _, worst = _compare(run, ref)
    print(
        f"\nanother prompt ({OTHER_ISL} tokens, slot {OTHER_SLOT}) on the traces of a {len(first)}-token prompt "
        f"(slot {SPLIT_SLOT}), {N_LAYERS} layers: {len(plans)} steps, {len(keys)} keys, {replays} replays, "
        f"{failures} failed captures, traced prefill {seconds:.2f} s\n  traced vs eager: {_fmt(worst)}"
    )
    model.slots.free(OTHER_SLOT)
    tracer.release()
    decode_trace.release()
    assert replays == len(plans) and failures == 0, f"{replays} of {len(plans)} steps replayed, {failures} failures"
    last, same, median, top1 = worst
    assert last >= PCC and same and median >= PCC, f"traced vs eager below the bar: {_fmt(worst)}"
