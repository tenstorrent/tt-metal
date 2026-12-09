"""entry_memo: in-process A/B of the whole gen_move call, baseline (HEAD code) vs the memo candidate
(memo_patch.apply()), stock ttnn.move in the same process. Blocks of N calls per impl, block order
alternated over ROUNDS (A B S, then S B A, ...). Each call gets a fresh build_setup (same allocator
state, same d). Correctness: last_plan() and the output bytes of the candidate equal the baseline's.
Run: scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/entry_memo/test_entry_memo_ab.py
"""
import importlib
import statistics
import sys
import time
from pathlib import Path

import pytest
import torch
import ttnn
from eval.golden_tests.gen_move import helpers as H

sys.path.insert(0, str(Path(__file__).parent))
import memo_patch as M  # noqa: E402

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
N = 60
ROUNDS = 3
pc = time.perf_counter_ns


def _block(impl, hole, tin, device):
    if impl == "cand":
        M.apply()
    else:
        M.revert()
    tot, plans, last = [], [], None
    for i in range(N + 3):
        x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ttnn.synchronize_device(device)
        t0 = pc()
        out = ttnn.move(x) if impl == "stock" else G.gen_move(x)
        t1 = pc()
        ttnn.synchronize_device(device)
        if i >= 3:
            tot.append((t1 - t0) / 1e3)
        if impl != "stock":
            plans.append(dict(G.last_plan()))
        if i == N + 2:
            last = ttnn.to_torch(out)
        ttnn.deallocate(out)
        for k in keep:
            ttnn.deallocate(k)
    M.revert()
    return statistics.median(tot), plans, last


@pytest.mark.parametrize("hole", ["above_half", "above_full", "none"])
def test_ab(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    orders = [("base", "cand", "stock"), ("stock", "cand", "base")]
    res = {"base": [], "cand": [], "stock": []}
    ref = {}
    for r in range(ROUNDS):
        for impl in orders[r % 2]:
            med, plans, last = _block(impl, hole, tin, device)
            res[impl].append(med)
            if impl != "stock":
                if "plans" not in ref:
                    ref["plans"], ref["out"] = plans, last
                assert plans == ref["plans"], f"{impl} last_plan differs"
                assert torch.equal(last, ref["out"]), f"{impl} output differs"
    line = f"AB hole={hole} plan={ref['plans'][-1]} " + " ".join(
        f"{k}={statistics.median(v):.1f}[{','.join(f'{x:.1f}' for x in v)}]" for k, v in res.items()
    )
    print("\n" + line, flush=True)
