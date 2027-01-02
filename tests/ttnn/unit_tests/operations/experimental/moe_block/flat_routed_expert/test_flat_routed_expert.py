# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ttnn.experimental.moe_block.flat_routed_expert on one Blackhole chip (a 10-row grid):

* test_flat_routed_expert_pcc: GLM-5.3 and its Flash, and K3 with its down projection K split, at the Galaxy per-chip load
  against a torch reference of the bfp4-quantized weights, two calls (the second with a moved arena: the cache hit must
  patch every address).
* test_relu2_softcap_activation: two matrices an expert (Mistral 5 Flash).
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


def _run(op, device, x, counts, regions, **kwargs):
    y = op(_rm(x, ttnn.bfloat16, device), _rm(counts, ttnn.uint32, device), _rm(regions, ttnn.uint32, device), **kwargs)
    return ttnn.to_torch(y).float()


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
def test_flat_routed_expert_pcc(device, request, model, chunk, requested_split, k_split):
    md = cases.MODELS[model]
    wsets = cases.weight_sets(md["H"], md["I"])
    calls = [cases.case_inputs(model, chunk, seed) for seed in (1, 2)]
    lay = check_flat_experts(
        device, request, chunk, wsets, calls, act=md["act"], down_projection_k_split=requested_split
    )
    assert lay["down_projection_k_split"] == k_split, lay["down_projection_k_split_summary"]


def check_flat_experts(device, request, chunk, wsets, calls, *, act, down_projection_k_split=0, saturate=None):
    """Compare the chip's routed output against the stored weights across changing dispatches."""
    _skip_unless_supported(device)
    _, counts, _, gids, _ = calls[0]
    H, I = wsets[0][0].shape
    op = weights_py.FlatRoutedExpert(
        device,
        [[wsets[e % len(wsets)] for e in range(len(gids))]],
        m=chunk,
        H=H,
        I=I,
        gids=[gids],
        n_global=counts.shape[-1],
        act=act,
        layout=dict(down_projection_k_split=down_projection_k_split),
    )
    request.addfinalizer(op.close)
    q = lambda w: ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()  # noqa: E731
    wq = [tuple(q(w) for w in ws) for ws in wsets]
    pinned = None
    entries = None
    # Keep the dispatch spec fixed as the real expert counts change.
    rows = max(c[0].shape[0] for c in calls)
    for call, (x, c_, r_, _, spans) in enumerate(calls):
        x = torch.nn.functional.pad(x, (0, 0, 0, rows - x.shape[0]))
        y = _run(op, device, x, c_, r_)
        for e, (o, c) in enumerate(spans):
            if not c:
                continue
            # Sample the gated workload. Check every live row across a pin boundary.
            *gate, wu, wd = wq[e % len(wq)]
            sel = list(range(0, c, max(1, c // 48)))[:48] + [c - 1] if gate else slice(None)
            xe = x[o : o + c][sel].bfloat16().float()
            up = xe @ wu
            if e == saturate:
                assert up.abs().max() > 16
            ref = weights_py.act_ref(xe @ gate[0] if gate else None, up, act) @ wd
            actual = y[o : o + c][sel]
            ok, pcc = comp_pcc(ref, actual, 0.99)
            assert ok, (call, e, c, pcc)
            if not gate:
                assert (actual - ref).norm() < 0.1 * ref.norm()
        if entries is None:
            entries = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == entries, "a changed routing schedule missed the program cache"
        # the next call's per-call arena then sits lower: the cache hit must patch every address
        pinned = (
            None
            if pinned is not None
            else ttnn.from_torch(
                torch.zeros(32 * 110 // 16, 32),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
        )
    return op.lay


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize("bf16", [False, True], ids=["k_split8-bfp8", "columns-bf16"])
def test_relu2_softcap_activation(device, bf16):
    """Keep W1 and W2 exact in BFP4_B so only the activation and intermediate formats contribute."""
    _skip_unless_supported(device)
    rows, hidden = 2560, 1536
    # The production shape takes teams of eight. Without a K split a narrower intermediate fits both BF16 buffers in L1
    # and runs the same four up tiles per worker. Only the first 1536 lanes are live.
    intermediate = 5120 if bf16 else 7168
    up = torch.zeros((hidden, intermediate), dtype=torch.bfloat16)
    up[:, :hidden].fill_diagonal_(1)
    pair = up, up.T.contiguous()
    layout = dict(down_projection_k_split=1 if bf16 else 0, x_bf16=bf16, h_bf16=bf16)
    op = weights_py.FlatRoutedExpert(
        device,
        [[pair] * 32],
        m=rows,
        H=hidden,
        I=intermediate,
        gids=[list(range(32))],
        n_global=512,
        layout=layout,
        act="relu2_softcap",
    )
    try:
        assert op.lay["gate_up_pairs_per_core"] == 4
        assert op.lay["down_projection_k_split"] == (1 if bf16 else 8)
        # Test small signals independently so saturated rows cannot hide their error.
        x = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(4444))
        for part, scale in zip(x.chunk(5), (32.0, 4.0, 0.125, 0.008, 1.0), strict=True):
            part.mul_(scale)
        x[-512:] = torch.linspace(-32, 32, hidden)
        x = x.bfloat16()
        counts = torch.zeros(1, 512, dtype=torch.int32)
        counts[0, 0] = rows

        # The BF16 diagnostic needs two exact identity matmuls. Keep production on LoFi.
        actual = _run(
            op,
            device,
            x,
            counts,
            torch.zeros_like(counts),
            y_row_major=True,
            down_fp32=True,
            math_fidelity=4 if bf16 else 0,
        )
        expected = weights_py.act_ref(None, x.float(), "relu2_softcap")
        assert torch.isfinite(actual).all() and torch.all(actual >= 0)
        assert torch.count_nonzero(actual[x <= 0]) == 0
        for y, ref in zip(actual.chunk(5), expected.chunk(5), strict=True):
            error = (y - ref).norm() / ref.norm()
            assert error < (0.006 if bf16 else 0.03)
    finally:
        op.close()
