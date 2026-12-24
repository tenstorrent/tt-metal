# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""x_mcast_stream bake-off (see ttnn/ttnn/operations/relu2_expert_ffn/perf_experiments/x_mcast_stream/bench.py).

scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/relu2_expert_ffn/perf_experiments/x_mcast_stream/test_x_mcast_stream.py
"""

import json
import os

# Measure with: scripts/run_safe_pytest.sh --profile --no-py-zones <this file>; the generic_op rows of the CSV
# map 1:1, in order, to the keys this test writes to seq.json (post-process with summarize.py).

import torch
import ttnn

import importlib.util
import pathlib

_BENCH = pathlib.Path(ttnn.__file__).parent / "operations/relu2_expert_ffn/perf_experiments/x_mcast_stream/bench.py"
_spec = importlib.util.spec_from_file_location("xs_bench", _BENCH)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

L = 1536
CASES = {
    "typical": [96, 112, 64, 180, 75, 101, 140, 88, 59, 130, 97, 110, 85, 120, 70, 73],
    "hot": [1500, 80, 0, 220, 75, 400, 140, 88, 9, 130, 97, 610, 85, 320, 176, 70],
}
VARIANTS = os.environ.get("XS_VARIANTS", "baseline,raw_serial,chain,dual,dual_chain").split(",")
# (case, kb, delay_cycles) perf cells; correctness runs on (case, kb=16 / 24, delay 0)
PERF_CELLS = [
    ("hot", 16, 0),
    ("typical", 16, 0),
    ("hot", 24, 0),
    ("hot", 16, 3000),
    ("hot", 16, 6000),
]
_KEY = "DEVICE KERNEL DURATION [ns]"
OUT_JSON = os.environ.get("XS_OUT", str(os.path.join(os.path.dirname(bench.__file__), "results.json")))


_SEQ = []


def _read_ns(device, key=None):
    _SEQ.append(key)
    return []


def _setup(device, case, kb, check):
    counts = CASES[case]
    offs, R, sched = bench.rounds_of(counts, L, kb)
    torch.manual_seed(0)
    xt = torch.randn(R, L).bfloat16()
    x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    n = len(sched)
    rows = (len(bench.CHECK_CORES) * n if check else 1) * bench.M_BLK * 32
    out = ttnn.from_torch(
        torch.zeros(rows, kb * 32).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    return xt, x, out, counts, offs, sched


def _run(device, case, variant, kb, delay, check):
    xt, x, out, counts, offs, sched = _setup(device, case, kb, check)
    desc = bench.build(
        device, x, out, counts, offs, variant=variant, kb=kb, check=check, delay_cycles=delay, n_rounds=len(sched)
    )
    ttnn.generic_op([x, out], desc)
    ttnn.synchronize_device(device)
    return xt, out, sched


def _verify(xt, out, sched, kb):
    o = ttnn.to_torch(out)
    n = len(sched)
    blk = bench.M_BLK * 32
    bad = 0
    for j in range(len(bench.CHECK_CORES)):
        for t, (e, c, b, row0, m_t) in enumerate(sched):
            got = o[(j * n + t) * blk : (j * n + t) * blk + m_t * 32, :]
            exp = xt[row0 : row0 + m_t * 32, b * kb * 32 : (b + 1) * kb * 32]
            if not torch.equal(got, exp):
                bad += 1
    return bad


def test_x_mcast_stream(device):
    results = {"correct": {}, "perf": {}}
    # ---- correctness (bit-exact vs torch slices of x, 3 corner receivers, every round) ----
    for variant in VARIANTS:
        for case, kb in (("hot", 16), ("typical", 16), ("hot", 24)):
            xt, out, sched = _run(device, case, variant, kb, 0, True)
            bad = _verify(xt, out, sched, kb)
            _SEQ.append(f"correct/{variant}/{case}/kb{kb}")
            results["correct"][f"{variant}/{case}/kb{kb}"] = bad
            print(f"CORRECT {variant} {case} kb{kb}: bad_blocks={bad} of {3 * len(sched)}")
            assert bad == 0, f"{variant} {case} kb{kb}: {bad} mismatching blocks"
    # ---- perf: one run per cell, then the whole set again in reverse variant order ----
    order = [(cell, v) for cell in PERF_CELLS for v in VARIANTS]
    for pass_i, seq in enumerate((order, [(cell, v) for cell in PERF_CELLS for v in reversed(VARIANTS)])):
        for (case, kb, delay), v in seq:
            _, _, sched = _run(device, case, v, kb, delay, False)
            key = f"{case}/kb{kb}/d{delay}/{v}"
            ns = _read_ns(device, key)
            results["perf"].setdefault(key, {"rounds": len(sched), "ns": []})["ns"] += ns
            print(f"PERF pass{pass_i} {key}: rounds={len(sched)} ns={ns}")
    print("\n==== SUMMARY (DEVICE KERNEL DURATION [ns]) ====")
    for key, r in results["perf"].items():
        ns = sorted(r["ns"])
        med = ns[len(ns) // 2] if ns else float("nan")
        mb = r["rounds"] * bench.M_BLK * int(key.split("/kb")[1].split("/")[0]) * 2048
        print(
            f"{key:40s} rounds={r['rounds']:4d} ns={ns} per_round={med / r['rounds']:.0f} " f"mcast_GBps={mb / med:.1f}"
        )
    results["seq"] = _SEQ
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=1)
