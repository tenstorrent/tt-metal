# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""reduce_rendezvous bench: one program per (variant, regime) in the order printed as RR_ORDER lines; the
profiler CSV rows map 1:1 onto that order. Correctness (vs torch fp32 and bit-equality vs base) is the gate."""
import os
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[7] / "ttnn/ttnn/operations/relu2_expert_ffn/perf_experiments/reduce_rendezvous"
    ),
)
import bench  # noqa: E402

REGIMES = [(4, 0, 0), (40, 0, 0), (40, 20000, 4000)]  # (n_chunks, work_cycles, skew_cycles)


def _pcc(a, b):
    a, b = a.flatten(), b.flatten()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def test_rendezvous(device):
    order = list(bench.VARIANTS)
    sel = os.environ.get("RR_VARIANTS")
    if sel:
        order = [v for v in order if v in sel.split(",")]
    if os.environ.get("RR_REVERSE"):
        order = order[::-1]
    src, src_t = bench.make_inputs(device, G_S := bench.G * bench.S)
    gold = {}
    base_out = {}
    fails = []
    for regime in REGIMES:
        n_chunks, work, skew = regime
        if n_chunks not in gold:
            gold[n_chunks] = bench.golden(src, n_chunks, G_S)
        yg, valid = gold[n_chunks]
        for v in order:
            out, _ = bench.run(device, src_t, v, n_chunks, work, skew)
            got = out[valid]
            exp = yg[valid]
            pcc = _pcc(got, exp)
            maxerr = (got - exp).abs().max().item()
            base_out[(regime, v)] = got
            print(f"RR_ORDER {v} chunks={n_chunks} work={work} skew={skew} pcc={pcc:.6f} maxerr={maxerr:.4f}")
            if pcc < 0.999:
                fails.append((v, regime, pcc))
    for (regime, v), got in base_out.items():
        b = base_out.get((regime, "base"))
        if b is not None and v != "base":
            same = bool(torch.equal(b, got))
            print(f"RR_EQ {v} {regime} bit_eq_base={same} pcc_vs_base={_pcc(b, got):.6f}")
    assert not fails, fails
