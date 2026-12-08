# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""exp_loadmacro on a COPY of swa_halo_attention (swa_copy/), the exp implementation from SWA_EXP_VARIANT per call
(6 = j6, the op today; 20 sp; 21 splm -- see exp_variants.hpp).
test_correct: the golden chunk (LOOSE_CASES[0]) + the regression chunk sequence (first, follow-on, partial, SP-wrapped)
per variant: PCC >= 0.99999 + the ring checks, and back-to-back bit identity.
test_perf (run with --profile): golden chunk, SWA_BENCH_CALLS calls per variant in the order of SWA_EXP_ORDER."""

import os

import pytest
import ttnn

from eval.golden_tests.swa_halo_attention.feature_spec import FABRIC_CONFIG, GOLDEN_CHUNK, MESH_SHAPE
from eval.golden_tests.swa_halo_attention.helpers import TOLERANCES, Case, Tolerance, call, check_call, read_back
from exp_loadmacro.swa_copy import swa_halo_attention

PCC = Tolerance(pcc=TOLERANCES[(ttnn.bfloat8_b, True)])
SEQUENCE = [(1, 0, 5120), (1, 5120, 9120), (0, 0, 1280), (0, 1280, 6400), (0, 6400, 11520)]

pytestmark = [
    pytest.mark.parametrize("device_params", [{"fabric_config": FABRIC_CONFIG}], indirect=True),
    pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True),
]


def _variants():
    return [v for v in os.environ.get("SWA_EXP_ORDER", "6,21,20").split(",") if v]


def test_correct(mesh_device):
    import torch

    fails = []
    for v in _variants():
        os.environ["SWA_EXP_VARIANT"] = v
        res = []
        try:
            for seed, seq in ((0, [tuple(GOLDEN_CHUNK[k] for k in ("slot", "start", "end"))]), (11, SEQUENCE)):
                case = Case(mesh_device, seed=seed, **dict(zip(("slot", "start", "end"), seq[0])))
                for i, (slot, start, end) in enumerate(seq):
                    if i:
                        case.stage(slot=slot, start=start, end=end)
                    before = case.ring()
                    exp = case.expected(before)
                    out = call(swa_halo_attention, case)
                    met = check_call(out, case, before, exp, mesh_device=mesh_device, tolerance=PCC)
                    res.append((slot, start, end, round(float(met.pcc), 8)))
                    ttnn.deallocate(out)
            c0 = Case(mesh_device, seed=21, slot=0, start=0, end=5120)
            o1 = call(swa_halo_attention, c0)
            a = read_back(o1)
            ttnn.deallocate(o1)
            o2 = call(swa_halo_attention, c0)
            b = read_back(o2)
            ttnn.deallocate(o2)
            ident = all(torch.equal(x, y) for x, y in zip(a, b))
            print(f"VARIANT {v}: (slot,start,end,pcc) golden + sequence {res}; back-to-back identical {ident}")
            if not ident:
                fails.append(f"{v}: repeat not bit-identical")
        except Exception as e:  # noqa: BLE001
            print(f"VARIANT {v}: FAILED {e}")
            fails.append(f"{v}: {e}")
    assert not fails, fails


def test_perf(mesh_device):
    n = int(os.environ.get("SWA_BENCH_CALLS", "4"))
    case = Case(mesh_device, seed=0, **GOLDEN_CHUNK)
    for v in _variants():
        os.environ["SWA_EXP_VARIANT"] = v
        for _ in range(n):
            out = call(swa_halo_attention, case)
            ttnn.deallocate(out)
        ttnn.synchronize_device(mesh_device)
        print(f"BENCH variant {v} calls {n}")


DOMAIN_CHUNKS = [(1, 5120, 10240), (1, 0, 5120), (0, 1280, 6400), (1, 5120, 9120)]


def test_domain(mesh_device):
    """--profile: per chunk geometry, variants A,B (order alternates per chunk), 1 warm-up + SWA_DOMAIN_CALLS calls."""
    a, b = os.environ.get("SWA_DOMAIN_VARIANTS", "6,22").split(",")
    n = int(os.environ.get("SWA_DOMAIN_CALLS", "2"))
    for ci, (slot, start, end) in enumerate(DOMAIN_CHUNKS):
        case = Case(mesh_device, seed=0, slot=slot, start=start, end=end)
        for v in (a, b) if ci % 2 == 0 else (b, a):
            os.environ["SWA_EXP_VARIANT"] = v
            for _ in range(n + 1):
                out = call(swa_halo_attention, case)
                ttnn.deallocate(out)
            ttnn.synchronize_device(mesh_device)
            print(f"DOMAIN chunk {(slot, start, end)} variant {v} calls {n + 1}")
