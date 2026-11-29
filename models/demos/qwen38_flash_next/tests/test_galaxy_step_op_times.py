# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic (Galaxy, ~5-8 min, no Tracy): where a decode step's and a speculative step's device time goes, by model
function and by op, on the 4-layer random-weight stack (Flash-Next dims).

Why not Tracy: the 2026-11-29 profile grew the host capture to 293 M zones and
158 GB during the warm-up and never recorded the replays. Here every ttnn call the model's modules make
(models.demos.qwen38_flash_next.tt.*: their module-level `ttnn`) runs synchronized and timed, eager, for:
- "plain": greedy plain decode steps;
- "greedy k=3": greedy speculative steps (verify, MTP head, accept, chain);
- "sampled k=3": sampled speculative steps at generation_config (the Gumbel-coupled verify when QWEN38_SPEC_GUMBEL).
Each call is booked to (calling module, calling function) and to its op name; per step, largest first. Eager timing
includes each op's dispatch (~tens of us): small ops are inflated, so read the ranking of blocks (MoE, attention,
GDN, MTP head, LM head, sampler, glue) rather than absolute traced times. Printed lines: STEP_OPS <case> ... ."""

import sys
import time
from collections import defaultdict

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

K = 3
TOKENS = 2 * (K + 1) + 1  # at least 2 verify steps
TOP = 25
PREFIX = "models.demos.qwen38_flash_next.tt."


class _TimedTtnn:
    """ttnn with every call synchronized and timed, booked to its caller (module, function) and its op name."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.by_caller, self.by_op = defaultdict(float), defaultdict(float)
        self.calls = 0

    def __getattr__(self, name):
        attr = getattr(ttnn, name)
        if not callable(attr) or isinstance(attr, type) or name[0].isupper() or name in ("deallocate",):
            return attr

        def timed(*args, **kwargs):
            frame = sys._getframe(1)
            caller = f"{frame.f_globals.get('__name__', '?').replace(PREFIX, '')}.{frame.f_code.co_name}"
            ttnn.synchronize_device(self.mesh)
            t0 = time.perf_counter()
            out = attr(*args, **kwargs)
            ttnn.synchronize_device(self.mesh)
            ms = 1e3 * (time.perf_counter() - t0)
            self.by_caller[caller] += ms
            self.by_op[name] += ms
            self.calls += 1
            return out

        return timed


def _patch(proxy):
    """Every loaded model module's `ttnn` -> proxy -> [(module, its ttnn)] to restore."""
    patched = []
    for name, mod in list(sys.modules.items()):
        if name.startswith(PREFIX) and getattr(mod, "ttnn", None) is ttnn:
            patched.append((mod, mod.ttnn))
            mod.ttnn = proxy
    return patched


def _timed(mesh, run, steps_of):
    proxy = _TimedTtnn(mesh)
    patched = _patch(proxy)
    try:
        out = run()
    finally:
        for mod, original in patched:
            mod.ttnn = original
    return proxy, steps_of(out)


def _print(case, proxy, steps):
    total = sum(proxy.by_caller.values())
    print(f"STEP_OPS {case}: {steps} steps, {total / steps:.1f} ms per step eager-synchronized, "
          f"{proxy.calls / steps:.0f} ttnn calls per step")  # fmt: skip
    for kind, table in (("caller", proxy.by_caller), ("op", proxy.by_op)):
        for key, ms in sorted(table.items(), key=lambda kv: -kv[1])[:TOP]:
            print(f"STEP_OPS {case} {kind:6s} {key:60s} {ms / steps:8.3f} ms/step {100 * ms / total:5.1f} %")


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_step_op_times_galaxy(mesh_device):
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
    from models.demos.qwen38_flash_next.tt.sampling import UserParams

    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)  # eager: no traces, every op dispatched (and timed) per step
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(71))
    sampled = UserParams(temperature=1.0, top_k=20, top_p=0.95, seed=2026)

    # Each case's run with TOKENS tokens, and with 1 (the prefill and its first token only, the same path): the
    # second is subtracted, so the tables hold the decode / speculative steps alone.
    def plain(n):
        return gen.generate(prompts, n, stop_at_eos=False)

    def greedy(n):
        return gen.generate_speculative(prompts, n, K, stop_at_eos=False)

    def coupled(n):
        return gen.generate_speculative(prompts, n, K, stop_at_eos=False, sampling=sampled)

    cases = {
        "plain": (plain, lambda out: TOKENS - 1),
        f"greedy k={K}": (greedy, None),
        f"sampled k={K}": (coupled, None),
    }
    for run, _ in cases.values():  # compile every program first: the timed pass measures no compile
        run(TOKENS), run(1)
    ttnn.synchronize_device(mesh_device)
    for case, (run, steps_of) in cases.items():
        full, steps = _timed(mesh_device, lambda: run(TOKENS), steps_of or (lambda out: out.decode_steps))
        prefill, _ = _timed(mesh_device, lambda: run(1), lambda out: 0)
        for table, base in ((full.by_caller, prefill.by_caller), (full.by_op, prefill.by_op)):
            for key, ms in base.items():
                table[key] -= ms
        full.calls -= prefill.calls
        _print(case, full, max(steps, 1))
