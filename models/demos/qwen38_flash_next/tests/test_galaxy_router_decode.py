# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which MoE router the one-user-per-chip traced decode runs, and its output, on the Galaxy.

The bounded random-weight slot stack of test_galaxy_slots.py (4 layers, 64 experts) built with the standard or the
multicore router, after the serving startup (every prefill variant, then the decode trace of every QSA width; from
there on ensure_warm refuses any program variant not warmed). Every MoE layer's router call counters
(Qwen38MoE.router_calls, counted by the selection that ran) must show only the chosen selection at capture, the
active-configuration line must name it, and the replays must not run Python routing (the counters stay put). Then all
32 users are prefilled and decode traced steps; every user's logits must match HF on its own sequence.

Expert-set parity of the two routers against the FP32 reference with decisive / near-tie accounting, at 512 experts
and the slot layout's tokens per row: test_galaxy_moe.py::test_moe_router_selects_hf_experts (E512-slot-decode).

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_router_decode.py -s
Hardware only (sparse_sdpa).
"""

import pytest
import torch

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _check, _model
from models.demos.qwen38_flash_next.tt.moe import ROUTER_MULTICORE, ROUTER_TOPK
from models.demos.qwen38_flash_next.tt.run_config import active_config
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE, SlotDecodeTrace

DECODE_STEPS = 4
# Prompt lengths of the 32 users: below and above the QSA budget of the stack (256), two prefill chunks at most.
PROMPT_LENGTHS = (64, 130, 200, 300)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(2 * 3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("multicore_router", [False, True], ids=["standard-router", "multicore-router"])
def test_traced_slot_decode_runs_the_selected_router(mesh_device, multicore_router):
    model, hf_model, cfg = _model(mesh_device, multicore_router=multicore_router)
    expected = ROUTER_MULTICORE if multicore_router else ROUTER_TOPK
    moes = [layer.moe for layer in model.layers]
    assert all(moe.router_path == expected for moe in moes)

    model.warm_up_prefill()
    traced = SlotDecodeTrace(model)
    print(f"warm-up: decode traces {traced.warm_up()}")
    startup = traced.events()
    at_capture = [dict(moe.router_calls) for moe in moes]
    print(f"router calls per layer after the startup: {at_capture}")
    assert all(set(calls) == {expected} for calls in at_capture), f"expected only {expected}: {at_capture}"
    config = active_config(model, traced=True)
    assert config["router"] == expected and config["multicore_router"] == ("on" if multicore_router else "off")

    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(11)
    lengths = {s: PROMPT_LENGTHS[s % len(PROMPT_LENGTHS)] for s in range(rows * cols)}
    seqs = {s: torch.randint(0, cfg.vocab_size, (n + DECODE_STEPS,), generator=g) for s, n in lengths.items()}
    refs = {s: ref.run_causal_lm(hf_model, q[None])[0] for s, q in seqs.items()}
    out = model.prefill_slots({s: seqs[s][:n] for s, n in lengths.items()})
    for s, n in lengths.items():
        _check(out[s], refs[s][n - 1], f"slot {s} prefill {n}")
    after_prefill = [dict(moe.router_calls) for moe in moes]
    assert all(set(calls) == {expected} for calls in after_prefill), f"prefill ran another router: {after_prefill}"

    pos = dict(lengths)
    for step in range(DECODE_STEPS):
        tokens = torch.zeros(rows, cols, dtype=torch.long)
        for s in seqs:
            tokens[divmod(s, cols)] = seqs[s][pos[s]]
        logits = traced.decode(tokens, torch.ones(rows, cols, dtype=torch.bool))
        for s in seqs:
            _check(logits[divmod(s, cols)], refs[s][pos[s]], f"{expected} traced decode {step}: slot {s} at {pos[s]}")
            pos[s] += 1
    # Replays run the captured ops, no Python routing: the counters are those of the startup and the prefill.
    assert [dict(moe.router_calls) for moe in moes] == after_prefill, "a decode step ran outside the trace"
    assert traced.events() == startup, f"captured while decoding: {traced.events()} after startup {startup}"
