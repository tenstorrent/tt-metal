# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated Q matmul bake-off. Env: QMM_SHAPES ("Rb,Kt,C,kb;..."), QMM_VARIANTS (comma list), QMM_NCORES, QMM_RUNS,
QMM_ITERS, QMM_WDTYPE (bf8|bf16), QMM_ORDER (fwd|rev).

    scripts/run_safe_pytest.sh --run-all ttnn/ttnn/operations/indexer_fused/perf_experiments/q_matmul_efficiency/test_qmm_bench.py
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")

import json
import statistics
import sys
from pathlib import Path

import importlib

torch = importlib.import_module("torch")  # ttnn forbids a global torch import (pre-commit)
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
import qmm_bench as qb  # noqa: E402

_KEY = "DEVICE KERNEL DURATION [ns]"
SHAPES = [tuple(int(x) for x in s.split(",")) for s in os.environ.get("QMM_SHAPES", "5,48,2,4").split(";")]
VARIANTS = os.environ.get("QMM_VARIANTS", ",".join(qb.VARIANTS)).split(",")
NCORES = int(os.environ.get("QMM_NCORES", "1"))
RUNS = int(os.environ.get("QMM_RUNS", "5"))
ITERS = int(os.environ.get("QMM_ITERS", "1"))
FID = getattr(ttnn.MathFidelity, os.environ.get("QMM_FIDELITY", "HiFi2"))
WDTYPE = {"bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}[os.environ.get("QMM_WDTYPE", "bf8")]
OUT = Path(__file__).parent / "results.jsonl"


def _kernel_ns(device):
    ttnn.ReadDeviceProfiler(device)
    vals = []
    for programs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in programs:
            e = (getattr(p, "program_analyses_results", None) or {}).get(_KEY)
            if e is not None:
                vals.append(float(e.duration))
    return vals


def _metrics(ref, out):
    a, b = ref.flatten().double(), out.flatten().double()
    pcc = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    rrms = ((a - b).pow(2).mean().sqrt() / a.pow(2).mean().sqrt()).item()
    return pcc, rrms


def test_qmm_bench(device):
    variants = list(VARIANTS)
    if os.environ.get("QMM_ORDER", "fwd") == "rev":
        variants.reverse()
    for Rb, Kt, C, kb in SHAPES:
        tt_qr, tt_wqb, qr, wqb = qb.make_inputs(device, Rb=Rb, Kt=Kt, C=C, kb=kb, ncores=NCORES, wdtype=WDTYPE)
        ref = torch.bmm(qr, wqb)
        rows = []
        for v in variants:
            G = qb.VARIANTS[v].get("G", 1) or (Kt // kb)
            if (Kt // kb) % G or qb.resident_blocks(Rb, Kt, kb) % G:
                continue
            tt_out = qb.alloc_out(device, Rb=Rb, C=C, ncores=NCORES)
            desc = qb.descriptor(
                tt_qr, tt_wqb, tt_out, variant=v, Rb=Rb, Kt=Kt, C=C, kb=kb, ncores=NCORES, iters=ITERS, fidelity=FID
            )
            ttnn.generic_op([tt_qr, tt_wqb, tt_out], desc)
            ttnn.synchronize_device(device)
            _kernel_ns(device)
            out = qb.out_rowmajor(tt_out, variant=v, Rb=Rb, C=C, ncores=NCORES)
            pcc, rrms = (float("nan"), float("nan")) if v == "stub" else _metrics(ref, out)
            samples = []
            for _ in range(RUNS):
                ttnn.generic_op([tt_qr, tt_wqb, tt_out], desc)
                ttnn.synchronize_device(device)
                samples += _kernel_ns(device)
            med = statistics.median(samples)
            rows.append((v, med, min(samples), max(samples), pcc, rrms))
            with OUT.open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            shape=[Rb, Kt, C, kb],
                            fidelity=str(FID),
                            ncores=NCORES,
                            iters=ITERS,
                            wdtype=str(WDTYPE),
                            variant=v,
                            ns=med,
                            min=min(samples),
                            max=max(samples),
                            pcc=pcc,
                            rrms=rrms,
                        )
                    )
                    + "\n"
                )
            ttnn.deallocate(tt_out)
        ttnn.deallocate(tt_qr)
        ttnn.deallocate(tt_wqb)
        base = next((r[1] for r in rows if r[0] == "helper"), rows[0][1])
        print(f"\nQMM Rb={Rb} Kt={Kt} C={C} kb={kb} ncores={NCORES} iters={ITERS} w={WDTYPE} {FID}")
        print(f"  {'variant':18s} {'ns':>9s} {'min':>9s} {'max':>9s} {'vs helper':>9s} {'pcc':>9s} {'relrms':>8s}")
        for v, med, lo, hi, pcc, rrms in rows:
            print(f"  {v:18s} {med:9.0f} {lo:9.0f} {hi:9.0f} {base / med:9.3f} {pcc:9.6f} {rrms:8.5f}")
        for v, *_, pcc, _r in rows:
            if v != "stub":
                assert pcc > 0.999, f"{v}: pcc {pcc}"
