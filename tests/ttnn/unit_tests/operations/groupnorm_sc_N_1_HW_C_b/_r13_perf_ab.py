# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

r"""Refinement 13 same-session device-time A/B (not collected by default: leading underscore).

Every golden perf case (feature_spec._PERF_CASES, in its golden placement / layout / in_place / output memory) runs
twice in one process: first through a pre-R13 copy of the op (package ttnn.operations._gn_r13_base: the whole op -
Python, compute, reader, writer, vendor - at commit 1f04bfa4; the R13 debug changed the writer and the program
descriptor too), then through the current op. Build the copy first:

    B=ttnn/ttnn/operations/_gn_r13_base; S=ttnn/ttnn/operations/groupnorm_sc_N_1_HW_C_b
    mkdir -p $B/kernels/vendor && for f in $(git ls-tree -r --name-only 1f04bfa4 $S/ | grep -E "^$S/[^/]+\.py$|^$S/kernels/"); \
        do git show 1f04bfa4:$f > $B/${f#$S/}; done

and run under the profiler:

    [R13_AB_CASES=rm_ip,tile_] scripts/run_safe_pytest.sh --profile --no-py-zones <this file>

The GenericOp rows of ops_perf_results alternate base, r13 per case (case order = test order; R13_AB_REPS repeats the
sequence; perf_experiments/r13_ab/parse_abn.py groups them); the large-mean cases
(LARGE_MEAN, centred pass 2 on r13) are informational, not part of the 3% gate. No correctness check here.
"""

import importlib
import os

import pytest
import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import _PERF_CASES
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b as op_r13

G8x8 = (8, 8)
LARGE_MEAN = [
    # name, inputs, layout, in_place, eps, mean, std
    ("lm_unet_rm_ip_4096x640_m100", ((1, 1, 4096, 640), 32, G8x8), ttnn.ROW_MAJOR_LAYOUT, True, 1e-5, 100.0, 1.0),
    ("lm_vae_tile_16384x512_m3e4", ((1, 1, 16384, 512), 32, G8x8), ttnn.TILE_LAYOUT, False, 1e-6, 3.0e4, 4.0e3),
    ("lm_dram_512x768_m100", ((1, 1, 512, 768), 32), ttnn.TILE_LAYOUT, False, 1e-6, 100.0, 1.0),
]


# R13_AB_CASES=<substr>,<substr>: keep only cases whose name contains one of them (the tracy wrapper splits -k).
_SEL = [t for t in os.environ.get("R13_AB_CASES", "").split(",") if t]


def _pick(cases):
    return [c for c in cases if not _SEL or any(t in c[0] for t in _SEL)]


# R13_AB_EXTRA=<package>[,<package>...]: more ttnn.operations.<package> op copies, run between base and r13 (e.g.
# _gn_r13_commit, the op at the Refinement 13 commit 13718f2c), so the CSV holds 2 + len(extra) rows per case.
_EXTRA = [t for t in os.environ.get("R13_AB_EXTRA", "").split(",") if t]


# R13_AB_REPS=<n>: run the variant sequence n times per case (interleaved), for cases whose single-run device time is
# noisy (the L1-interleaved xtts cases swing several % between identical builds); parse_abn.py takes the median.
_REPS = int(os.environ.get("R13_AB_REPS", "1"))


def _variants():
    import ttnn.operations.groupnorm_sc_N_1_HW_C_b as cur_mod

    mods = [("base", importlib.import_module("ttnn.operations._gn_r13_base"))]
    mods += [(e, importlib.import_module(f"ttnn.operations.{e}")) for e in _EXTRA]
    mods += [("r13", cur_mod)]
    if os.environ.get("R13_AB_ZONES"):  # per-chunk device zones in every build (breakdowns only)
        for _, m in mods:
            m.TUNING_OVERRIDES["chunk_zones"] = True
    return [(name, m.groupnorm_sc_N_1_HW_C_b) for name, m in mods]


def _input_cfg(inputs, layout, device):
    extra = inputs[2] if len(inputs) > 2 else None
    if isinstance(extra, tuple):
        return block_shard_memory_config(inputs[0], extra, layout=layout, dtype=ttnn.bfloat16, device=device)
    if extra == "L1":
        return ttnn.L1_MEMORY_CONFIG
    return ttnn.DRAM_MEMORY_CONFIG


def _run(device, inputs, layout, in_place, eps, mean=0.0, std=1.0):
    """Each variant gets a fresh input, allocated from the same allocator state: the plan's L1 budget is the lowest
    live L1 buffer (l1_cb_budget), so a variant run on a re-uploaded shard could plan a different residency."""
    from ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor import l1_cb_budget

    shape, G = inputs[0], inputs[1]
    C = shape[-1]
    torch.manual_seed(0)
    x = (torch.randn(shape, dtype=torch.float32) * std + mean).to(torch.bfloat16)
    g = ttnn.from_torch(torch.randn((1, 1, 1, C)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    b = ttnn.from_torch(torch.randn((1, 1, 1, C)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    cfg = _input_cfg(inputs, layout, device)
    out_kw = {"memory_config": ttnn.L1_MEMORY_CONFIG} if inputs[2:] == ("L1",) else {}
    budgets = []
    for name, fn in _variants() * _REPS:
        tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=cfg)
        budgets.append(l1_cb_budget(device))
        out = fn(tt_x, G, gamma=g, beta=b, eps=eps, in_place=in_place, **out_kw)
        ttnn.synchronize_device(device)
        # In place, out aliases tt_x's buffer: it stays allocated until both handles let go.
        out.deallocate()
        tt_x.deallocate()
        del out, tt_x
    print(f"\nR13_AB l1_cb_budget per variant: {budgets}", flush=True)
    assert len(set(budgets)) == 1, f"variants saw different L1 budgets {budgets}: not a like-for-like A/B"


@pytest.mark.parametrize("name, inputs, layout, in_place, eps", _pick(_PERF_CASES), ids=[c[0] for c in _pick(_PERF_CASES)])
def test_perf_ab(device, name, inputs, layout, in_place, eps):
    _run(device, inputs, layout, in_place, eps)


@pytest.mark.parametrize(
    "name, inputs, layout, in_place, eps, mean, std", _pick(LARGE_MEAN), ids=[c[0] for c in _pick(LARGE_MEAN)]
)
def test_perf_ab_large_mean(device, name, inputs, layout, in_place, eps, mean, std):
    _run(device, inputs, layout, in_place, eps, mean, std)
