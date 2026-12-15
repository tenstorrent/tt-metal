# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the instruction budget of the D-749 R1 merge kernel's compute. ``ttnn/fused/draft_merge/kernels/merge_compute.h`` (the code ``merge.cpp`` includes) is compiled with the sfpi RISC-V compiler at the kernel flags
(``tests/draft_merge_budget_probe.cpp``) and EXECUTED by ``tests/rv32_count.py`` on concrete gathered payloads (every kind of ``device_merge_sim.chip_lists``, n = 28 = B 4 x K 7 and the full tile n = 32): the run is (a) a
functional check of the real compiler output against the production merge (cand / vals / pidx / sidx bit for bit) and (b) the dynamic instruction count -> the time of the compute at the AICLK (1.35 GHz), CPI 1 and a pessimistic CPI 2
(in-order core, L1 loads). The NoC reads / writes of the kernel are not in it (~1-3 us for ~100 small transfers). CPU only; nothing here touches a device or the simulator."""

from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests import rv32_count as rc
from models.demos.blackhole.qwen4_35b_a3b.tests.device_merge_sim import PER, TK, TP, chip_lists, oracle
from models.demos.blackhole.qwen4_35b_a3b.tests.test_draft_merge_no_device import payload

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parent / "ttnn" / "fused" / "draft_merge" / "kernels"
PROBE = HERE / "draft_merge_budget_probe.cpp"
IN, ANC, CAND, PIDX, SIDX, VALS = 0x10000, 0x20000, 0x30000, 0x31000, 0x32000, 0x33000
GHZ = 1.35
GATE_US_CPI2 = 250.0  # the compute of the whole merge at CPI 2 must stay under this (the stock-op chain measured ~700 us on silicon, v5 window). Measured 2026-12-15: ~115k instructions = 85 us at CPI 1
KINDS = ["normal", "ties", "neg", "mixed", "alltie", "boundary"]


@pytest.fixture(scope="module")
def prog():
    asm = rc.compile_asm(PROBE, includes=[KERNELS], opt="O2")
    return {n: rc.Program(asm, f"probe_merge_{n}") for n in (28, 32)}


def run(prog, kind, B, k, seed=0):
    n = B * k
    rng = np.random.default_rng(seed)
    vals, ids = chip_lists(rng, n, kind)
    x = rng.integers(0, TP * PER, size=B)
    x[0], x[1] = 5, PER
    want_cand, want_val, want_pp, want_ss = oracle(vals, ids, x, B, k)
    mem = {IN + i: b for i, b in enumerate(payload(vals, ids).astype("<u4").tobytes())}
    anc = np.broadcast_to(x[:, None], (B, TK)).astype("<u4")
    mem.update({ANC + i: b for i, b in enumerate(anc.tobytes())})
    res = []
    for c in range(TP):
        m = dict(mem)
        _, steps = prog[n].run([IN, ANC, c * PER, CAND, PIDX, SIDX, VALS], m, max_steps=4_000_000)
        rd = lambda a, cnt, dt: np.frombuffer(
            bytes(m.get(a + i, 0) for i in range(cnt * np.dtype(dt).itemsize)), dtype=dt
        )  # noqa: E731
        got_c = rd(CAND, n * TK, "<u4").reshape(n, TK)
        got_p = rd(PIDX, n * TK, "<u4").reshape(n, TK)
        got_s = rd(SIDX, n * TK, "<u4").reshape(n, TK)
        got_v = np.zeros((n, TK), np.float32)
        tile = rd(VALS, 1024, "<u2")
        for r in range(n):
            for s in range(TK):
                got_v[r, s] = np.uint32(int(tile[((r >> 4) << 9) + ((r & 15) << 4) + s]) << 16).view(np.float32)
        assert np.array_equal(got_c, want_cand.numpy().astype(np.uint32)), (kind, c, "cand")
        assert np.array_equal(got_v, want_val.numpy()), (kind, c, "vals")
        assert np.array_equal(got_p, want_pp[c].numpy().astype(np.uint32)), (kind, c, "pidx")
        assert np.array_equal(got_s, want_ss[c].numpy().astype(np.uint32)), (kind, c, "sidx")
        res.append(steps)
    return res


@pytest.mark.parametrize("B,k", [(4, 7), (4, 8)])
def test_compiled_merge_is_exact_and_within_budget(prog, B, k):
    worst, rows = 0, []
    for kind in KINDS:
        steps = max(run(prog, kind, B, k))
        rows.append((kind, steps))
        worst = max(worst, steps)
    us1, us2 = worst / GHZ / 1e3, 2 * worst / GHZ / 1e3
    print(
        f"\nmerge compute B={B} K={k}: instructions by kind {rows}; worst {worst} = {us1:.1f} us at CPI 1, {us2:.1f} us at CPI 2 (1.35 GHz)"
    )
    assert us2 < GATE_US_CPI2, (worst, us2)
