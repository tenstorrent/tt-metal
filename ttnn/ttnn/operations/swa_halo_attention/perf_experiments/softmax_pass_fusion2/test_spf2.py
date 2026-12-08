# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""softmax_pass_fusion2 bench: the op COPY in ./op on the perf-focus chunk (LOOSE_CASES[0] = GOLDEN_CHUNK).
Variant = SWA_SPF2 env var (comma list of compute defines SPF2_<NAME>). Call 0 is correctness-gated (PCC + ring via
helpers.check_call, prints the metrics); calls 1..N_CALLS are the perf calls (run with run_safe_pytest.sh --profile
--no-py-zones, analyze with ../_coordinator/analyze.py)."""

import os

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention.feature_spec import GOLDEN_CHUNK
from eval.golden_tests.swa_halo_attention.helpers import Case, call, check_call, read_back
from eval.metrics import Tolerance
from ttnn.operations.swa_halo_attention.perf_experiments.softmax_pass_fusion2.op import swa_halo_attention

N_CALLS = 5

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": ttnn.FabricConfig.FABRIC_2D}], indirect=True),
    pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True),
]


def test_spf2(mesh_device):
    chunk = dict(GOLDEN_CHUNK)
    if os.environ.get("SWA_SPF2_CHUNK"):  # domain sweep: "slot,start,end"
        sl, st, en = (int(x) for x in os.environ["SWA_SPF2_CHUNK"].split(","))
        chunk.update(slot=sl, start=st, end=en)
    print(f"SPF2_CHUNK {chunk}")
    case = Case(mesh_device, seed=0, **chunk)
    before = case.ring()
    expected = case.expected(before)
    out = call(swa_halo_attention, case)
    m = check_call(out, case, before, expected, mesh_device=mesh_device, tolerance=Tolerance(pcc=0.99999))
    print(f"SPF2_VARIANT={os.environ.get('SWA_SPF2', '')!r} METRICS {m}")
    import torch, pathlib

    var = (os.environ.get("SWA_SPF2", "") or "baseline") + os.environ.get("SWA_SPF2_CHUNK", "").replace(",", "_")
    o = torch.stack(read_back(out))
    dump = pathlib.Path(__file__).parent / "logs" / f"out_{var.replace(',', '+')}.pt"
    torch.save(o, dump)
    base = (
        pathlib.Path(__file__).parent
        / "logs"
        / f"out_baseline{os.environ.get('SWA_SPF2_CHUNK', '').replace(',', '_')}.pt"
    )
    if base.exists() and not var.startswith("baseline"):
        b = torch.load(base)
        d = (o - b).abs()
        print(f"SPF2_VS_BASELINE max_abs={d.max().item():.3e} n_diff={(d > 0).sum().item()} of {d.numel()}")
    ttnn.deallocate(out)
    for _ in range(N_CALLS):
        out = call(swa_halo_attention, case)
        ttnn.deallocate(out)
    ttnn.synchronize_device(mesh_device)
