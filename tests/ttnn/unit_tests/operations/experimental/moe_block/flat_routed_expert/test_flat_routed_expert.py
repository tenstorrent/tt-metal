# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.experimental.moe_block.flat_routed_expert on one Blackhole chip (a 10-row grid):

* test_flat_routed_expert_pcc: GLM-5.3 and its Flash, and K3 with its down projection K split, at the Galaxy per-chip load
  against a torch reference of the bfp4-quantized weights, two calls (the second with a moved arena: the cache hit must
  patch every address).
"""

import importlib.util
from pathlib import Path

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_pcc

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cases = _load("flat_cases", HERE / "flat_cases.py")
weights_py = _load(
    "flat_routed_expert_weights",
    REPO / "ttnn/cpp/ttnn/operations/experimental/moe_block/flat_routed_expert/flat_routed_expert_weights.py",
)


def _skip_unless_supported(device):
    if ttnn.get_arch_name() != "blackhole":
        pytest.skip("Blackhole only")
    if device.compute_with_storage_grid_size().y < 10:
        pytest.skip("laid out for a 10-row Blackhole grid")


def _rm(t, dt, device):
    return ttnn.from_torch(
        t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _op(device, model, chunk, weights, layout=None):
    md, pc = cases.MODELS[model], cases.per_chip(model, "8x4", chunk)
    E = pc["epc"]
    gids = [(md["E"] // E) * e + 1 for e in range(E)]
    return weights_py.FlatRoutedExpert(
        device,
        weights,
        m=chunk,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act=md["act"],
        pin=1,
        layout=layout,
    )


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize(
    "model, chunk, requested_split, k_split",
    [
        ("glm53_flash", 5120, 0, 1),
        ("glm53", 10240, 0, 1),  # (loads of ten row tiles: the down weights read on NoC 0)
        ("k3", 2560, 0, 2),
        ("k3", 10240, 0, 2),
        ("k3", 2560, 4, 4),
        ("narrow", 10240, 0, 2),  # (two output columns a core without the split)
    ],
    ids=lambda v: str(v),
)
def test_flat_routed_expert_pcc(device, model, chunk, requested_split, k_split):
    _skip_unless_supported(device)
    md, E = cases.MODELS[model], cases.per_chip(model, "8x4", chunk)["epc"]
    wsets = cases.weight_sets(md["H"], md["I"])
    layout = dict(down_projection_k_split=requested_split)
    op = _op(device, model, chunk, [[wsets[e % cases.N_W] for e in range(E)]], layout)
    assert op.lay["down_projection_k_split"] == k_split, op.lay["down_projection_k_split_summary"]
    q = lambda w: ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()  # noqa: E731
    wq = [tuple(q(w) for w in ws) for ws in wsets]
    pinned = []
    entries = None
    # (the dispatch buffer's spec is the program's: both calls' x padded to one row count - only the counts differ)
    calls = [cases.case_inputs(model, chunk, seed) for seed in (1, 2)]
    rows = max(c[0].shape[0] for c in calls)
    for call, (x, c_, r_, _, spans) in enumerate(calls):
        x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
        y = op(
            _rm(x, ttnn.bfloat16, device),
            _rm(c_, ttnn.uint32, device),
            _rm(r_, ttnn.uint32, device),
            y_row_major=k_split > 1,
        )
        y = ttnn.to_torch(y).float()
        for e, (o, c) in enumerate(spans):
            if not c:
                continue
            sel = list(range(0, c, max(1, c // 48)))[:48] + [c - 1]
            xe = x[o : o + c][sel].to(torch.bfloat16).float()
            wg, wu, wd = wq[e % cases.N_W]
            ref = weights_py.act_ref(xe @ wg, xe @ wu, md["act"]) @ wd
            ok, pcc = comp_pcc(ref, y[o : o + c][sel], 0.99)
            assert ok, (call, e, c, pcc)
        if entries is None:
            entries = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == entries, "the second call missed the program cache"
        # the next call's per-call arena then sits lower: the cache hit must patch every address
        pinned.append(
            ttnn.from_torch(
                torch.zeros(32 * 110 // 16, 32),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        )
    op.close()
