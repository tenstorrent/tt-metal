# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""follower_decouple bake-off: band-sharing protocol variants of the swa_halo_attention reader, run through a copy of
the op package (swa_fd/) so the full 8-chip contention is real.

  perf : scripts/run_safe_pytest.sh --profile --no-py-zones <this file> -k "perf and (base or split)"
         each selected variant: 1 warm-up call + N_CALLS measured calls, in parametrize order (analyze_fd.py splits
         the CSV by variant in that order).
  corr : scripts/run_safe_pytest.sh --run-all <this file> -k "corr and split"
         the acceptance chunk geometries (first chunk, steady state, partial, SP-wrapped, short first run, under
         window) + the 3-call sequence, gated by helpers.check_call.
"""

import os

import pytest
import ttnn

from eval.metrics import DEFAULT_TOLERANCES, Tolerance
from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.helpers import TOLERANCES, Case, call, run_case
from ttnn.operations.swa_halo_attention.perf_experiments.follower_decouple.swa_fd import swa_halo_attention
from ttnn.operations.swa_halo_attention.perf_experiments.follower_decouple.swa_fd import (
    swa_halo_attention_program_descriptor as desc,
)

N_CALLS = 5
TOL = Tolerance(pcc=TOLERANCES[(ttnn.bfloat8_b, True)], rms=DEFAULT_TOLERANCES[(ttnn.bfloat16, True)][1])

VARIANTS = {
    "base": [],
    "selffirst": ["FD_SELF_FIRST"],
    "split": ["FD_SPLIT"],
    "ksigfq": ["FD_KSIG", "FD_FQ_FIRST"],
    "push": ["FD_PUSH"],
    "pushksigfq": ["FD_PUSH", "FD_KSIG", "FD_FQ_FIRST"],
    "splitksigfq": ["FD_SPLIT", "FD_KSIG", "FD_FQ_FIRST"],
    "selffirstksigfq": ["FD_SELF_FIRST", "FD_KSIG", "FD_FQ_FIRST"],
    "splitpush": ["FD_SPLIT", "FD_PUSH"],
}

CHUNKS = {
    "first_chunk": (0, 0, 5120),
    "steady_state": (1, 5120, 10240),
    "partial_unaligned_end": (1, 5120, 9000),
    "sp_wrapped_start": (0, 1280, 6400),
    "short_first_run": (1, 2496, 7616),
    "under_window": (0, 0, 50),
}

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


# FD_PERF_ORDER=a,b,c runs only those variants, in that order (to alternate the order between runs)
PERF_ORDER = [v for v in os.environ.get("FD_PERF_ORDER", ",".join(VARIANTS)).split(",") if v]


@pytest.mark.parametrize("variant", PERF_ORDER, ids=[f"perf_{v}" for v in PERF_ORDER])
def test_perf(mesh_device, variant):
    desc.FD_FLAGS = VARIANTS[variant]
    print(f"FD_VARIANT_ORDER {variant}")
    chunk = os.environ.get("FD_PERF_CHUNK")  # a CHUNKS key for the domain sweep; default the golden perf chunk
    if chunk:
        slot, start, end = CHUNKS[chunk]
        case = Case(mesh_device, seed=0, slot=slot, start=start, end=end)
    else:
        case = Case(mesh_device, seed=0, **GOLDEN_CHUNK)
    for _ in range(N_CALLS + 1):
        out = call(swa_halo_attention, case)
        ttnn.deallocate(out)
    ttnn.synchronize_device(mesh_device)
    ttnn.ReadDeviceProfiler(mesh_device)


@pytest.mark.parametrize("chunk", list(CHUNKS.values()), ids=list(CHUNKS.keys()))
@pytest.mark.parametrize("variant", list(VARIANTS), ids=[f"corr_{v}" for v in VARIANTS])
def test_corr_chunk(mesh_device, variant, chunk):
    import torch

    desc.FD_FLAGS = VARIANTS[variant]
    torch.manual_seed(42)
    slot, start, end = chunk
    case = Case(mesh_device, seed=42, slot=slot, start=start, end=end)
    out = run_case(swa_halo_attention, case, tolerance=TOL)
    ttnn.deallocate(out)


@pytest.mark.parametrize("variant", list(VARIANTS), ids=[f"corr_{v}" for v in VARIANTS])
def test_corr_sequence(mesh_device, variant):
    import torch

    desc.FD_FLAGS = VARIANTS[variant]
    torch.manual_seed(42)
    seq = [(0, 0, 5120), (0, 5120, 10240), (0, 10240, 12345)]
    case = Case(mesh_device, seed=43, slot=seq[0][0], start=seq[0][1], end=seq[0][2])
    for i, (slot, start, end) in enumerate(seq):
        if i:
            case.stage(slot=slot, start=start, end=end)
        out = run_case(swa_halo_attention, case, tolerance=TOL)
        ttnn.deallocate(out)
