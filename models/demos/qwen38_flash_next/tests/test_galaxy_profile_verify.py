# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One device profile of a plain decode step and a one-pass verify step at k = 1 on the 4-layer random stack, for
phase99's analyze_verify_profile.py (run_hw.sh stage prof_verify_k1 runs it under `python -m tracy`). NOT run yet.

Traced (default): the warm-up captures the plain decode and the verify / commit traces; a few plain steps and verify
steps replay them. The test prints `PROFILE_TRACES {json}`: the trace ids of every plain decode, verify and commit
trace with their QSA widths, for analyze_verify_profile.py --plain trace:ID --verify trace:ID --commit trace:ID.
QWEN38_PROFILE_EAGER=1: the same steps eager, the verify step last (then its commit), for --plain step:-2 (the last
plain step before the verify) --verify step:-1 --commit tail, if the profile holds no trace replays.
The switches (QWEN38_SPEC_GDN_SCAN, ...) come from the environment, so one stage can run it on and off.
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE

PLAIN_STEPS = 3  # tokens of the plain generate (2 decode steps after the prefill's token)
SPEC_TOKENS = 4  # tokens of the speculative generate at k = 1 (at least 2 verify steps)
K = 1


def _trace_id(tid):
    """A trace id as the profile's METAL TRACE ID column shows it (an int), or its repr."""
    for get in (int, lambda t: int(t.get()), lambda t: int(t.id)):
        try:
            return get(tid)
        except (TypeError, ValueError, AttributeError):
            continue
    return repr(tid)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="hardware only")
def test_profile_plain_and_verify_k1(mesh_device):
    from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model
    from models.demos.qwen38_flash_next.tests.test_galaxy_speculative import _repeating_prompts
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    eager = os.environ.get("QWEN38_PROFILE_EAGER", "0") == "1"
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(71))
    if not eager:
        gen.trace, gen.spec_tokens = True, K
    # Warm-up pass (compiles, captures every trace), then a device-profiler read, then the profiled pass: the replays.
    # One read of the whole run at the end grew the process past 260 GB on 32 chips (2026-11-24); reading in parts,
    # as perf/bench.py --profile does, keeps each read to one part.
    gen.generate(prompts, PLAIN_STEPS, stop_at_eos=False)
    gen.generate_speculative(prompts, SPEC_TOKENS, K, stop_at_eos=False)
    ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)
    gen.generate(prompts, PLAIN_STEPS, stop_at_eos=False)
    ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)
    spec = gen.generate_speculative(prompts, SPEC_TOKENS, K, stop_at_eos=False)
    ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)
    print(f"verify steps {spec.decode_steps}, stats {gen.last_spec_stats}")
    if eager:
        print("PROFILE_TRACES " + json.dumps({"eager": True}))
        return
    decode = gen._decode_trace
    verify = gen._verify_traces[K]
    out = {
        "plain": {str(w): _trace_id(t[0]) for w, t in decode.traces.items()},
        "verify": {str(w): _trace_id(e["verify"]) for w, e in verify.traces.items()},
        "commit": {str(w): _trace_id(e["commit"]) for w, e in verify.traces.items()},
        "verify_replays": {str(w): n for w, n in verify.replays.items()},
        "commits": verify.commits,
    }
    print("PROFILE_TRACES " + json.dumps(out))
    gen.release_trace()
