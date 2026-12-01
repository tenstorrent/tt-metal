# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A compact cut of the golden suite (``eval/golden_tests/groupnorm_sc_N_1_HW_C_b``), run through the route fixture.

Every value of every axis the op lists in SUPPORTED appears in at least one case (combined freely across cases, not
as a product); the smallest golden INPUTS entry and the largest of each topology (DRAM, L1 interleaved, block sharded
ROW_MAJOR and COL_MAJOR, height sharded) are in it. A few of the golden LOOSE_CASES too: model perf-focus cases and
the large-mean accuracy cases (Refinement 13), both held to the golden PERF_TOLERANCE. Each case is a golden INPUTS entry in a golden-valid cell, built
and checked the way the golden suite does it: its input distribution, its reference
(``pytorch_groupnorm_sc_N_1_HW_C``), its tolerances, its placement contract (``check_placement``) and
``eval.metrics.check_output``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
import torch
import ttnn

from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.feature_spec import INPUTS, INVALID, LOOSE_CASES, PERF_TOLERANCE
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import (
    TOLERANCES,
    check_placement,
    create_ttnn_input_tensor,
    in_buffer_of,
    placement_of,
    pytorch_groupnorm_sc_N_1_HW_C,
    shard_kind_of,
    shard_memory_config,
)
from eval.metrics import check_output
from tests.ttnn.unit_tests.operations.groupnorm_sc_N_1_HW_C_b.pre_migration.test_acceptance import (  # noqa: F401
    _call,
    groupnorm_sc_N_1_HW_C_b_op,
)

BF16, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
_TORCH_DTYPE = {BF16: torch.bfloat16, F32: torch.float32, B8: torch.bfloat16}

# The op's SUPPORTED axis values today (ttnn/ttnn/operations/groupnorm_sc_N_1_HW_C_b/groupnorm_sc_N_1_HW_C_b.py).
SUPPORTED = {
    "dtype": [BF16, F32, B8],
    "layout": [TILE, RM],
    "alignment": ["tile_aligned", "hw_non_aligned", "c_non_aligned"],
    "affine": ["gamma_beta", "gamma_only", "no_affine"],
    "affine_dtype": [BF16, F32, B8, "none"],
    "affine_layout": [RM, TILE, "none"],
    "memory_layout": [
        ttnn.TensorMemoryLayout.INTERLEAVED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ],
    "shard_fit": ["none", "even", "ragged"],
    "in_place": [False, True],
    "in_buffer": ["DRAM", "L1"],
    "out_mem": ["default", "L1_INTERLEAVED"],
    "shard_orientation": ["none", "ROW_MAJOR", "COL_MAJOR"],
}


@dataclass(frozen=True)
class Cut:
    inputs: tuple
    dtype: object = BF16
    layout: object = TILE
    affine: str = "gamma_beta"
    affine_dtype: object = BF16
    affine_layout: object = RM
    in_place: bool = False
    out_mem: str = "default"
    # A LOOSE_CASES entry: its eps, tolerance and input statistics (mean / std: a large-mean case).
    eps: float = 1e-5
    tolerance: tuple | None = None
    mean: float | None = None
    std: float | None = None

    def axes(self):
        """The cell's labels, derived as the golden feature spec's taggers define them."""
        shape = self.inputs[0]
        N, _, HW, C = shape
        kind = shard_kind_of(self.inputs)
        if HW % 32 == 0 and C % 32 == 0:
            alignment = "tile_aligned"
        else:
            alignment = "c_non_aligned" if C % 32 else "hw_non_aligned"
        memory_layout = {
            None: ttnn.TensorMemoryLayout.INTERLEAVED,
            "BS": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            "COL": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            "HS": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        }[kind]
        return {
            "dtype": self.dtype,
            "layout": self.layout,
            "alignment": alignment,
            "affine": self.affine,
            "affine_dtype": "none" if self.affine == "no_affine" else self.affine_dtype,
            "affine_layout": "none" if self.affine == "no_affine" else self.affine_layout,
            "memory_layout": memory_layout,
            "shard_fit": _shard_fit(self.inputs, self.layout),
            "in_place": self.in_place,
            "in_buffer": in_buffer_of(self.inputs),
            "out_mem": self.out_mem,
            "shard_orientation": {None: "none", "BS": "ROW_MAJOR", "HS": "ROW_MAJOR", "COL": "COL_MAJOR"}[kind],
        }


def _ceil(n, m):
    return -(-n // m)


def _shard_fit(inputs, layout):
    grid = placement_of(inputs)
    if grid is None:
        return "none"
    N, _, HW, C = inputs[0]
    rows = N * HW
    hg, wg = (32, 32) if layout == TILE else (1, 8)
    kind = shard_kind_of(inputs)
    gx, gy = grid
    if kind == "HS":
        n = gx * gy
        sh = _ceil(_ceil(rows, n), hg) * hg
        if (n - 1) * sh >= rows:
            return "sparse"
        return "even" if sh * n == rows else "ragged"
    if kind == "COL":
        gx, gy = gy, gx
    sh = _ceil(_ceil(rows, gy), hg) * hg
    sw = _ceil(_ceil(C, gx), wg) * wg
    if (gy - 1) * sh >= rows or (gx - 1) * sw >= C:
        return "illegal"
    return "even" if sh * gy == rows and sw * gx == C else "ragged"


G8 = (8, 8)
CUT = [
    pytest.param(Cut(((1, 1, 32, 32), 1)), id="smallest_dram_32x32_g1"),
    pytest.param(Cut(((28, 1, 6360, 768), 32)), id="largest_dram_28x6360x768_g32"),
    pytest.param(
        Cut(((1, 1, 64, 1280), 32), dtype=F32, layout=RM, affine="gamma_only", affine_dtype=F32, affine_layout=TILE),
        id="dram_fp32_rm_gamma_only_fp32_tile",
    ),
    pytest.param(
        Cut(((1, 1, 128, 100), 1), dtype=B8, affine_dtype=B8, affine_layout=TILE),
        id="dram_bf8b_c_non_aligned_bf8b_tile",
    ),
    pytest.param(Cut(((2, 1, 64, 288), 9), layout=RM, affine="no_affine"), id="dram_rm_no_affine_g9"),
    pytest.param(Cut(((1, 1, 4096, 320), 32, "L1"), out_mem="L1_INTERLEAVED"), id="largest_l1_4096x320_l1_out"),
    pytest.param(Cut(((1, 1, 505, 1024), 32, "L1"), layout=RM), id="l1_rm_hw_non_aligned_505x1024"),
    pytest.param(Cut(((1, 1, 1024, 1280), 32, G8)), id="bs_tile_even_1024x1280_8x8"),
    pytest.param(
        Cut(((1, 1, 1024, 1280), 32, (7, 8)), layout=RM, in_place=True), id="bs_rm_ragged_1024x1280_7x8_in_place"
    ),
    pytest.param(
        Cut(((1, 1, 16384, 384), 32, G8), layout=RM, in_place=True), id="largest_bs_rm_16384x384_8x8_in_place"
    ),
    pytest.param(Cut(((1, 1, 4096, 1152), 32, G8)), id="bs_tile_ragged_4096x1152_8x8"),
    pytest.param(
        Cut(((1, 1, 131072, 32), 8, G8, "HS"), layout=RM, in_place=True), id="largest_hs_rm_131072x32_8x8_in_place"
    ),
    pytest.param(Cut(((1, 1, 4096, 1024), 32, (8, 4), "HS")), id="largest_hs_tile_4096x1024_8x4"),
    pytest.param(Cut(((1, 1, 1920, 256), 16, (5, 4), "HS")), id="hs_tile_1920x256_5x4"),
    pytest.param(Cut(((1, 1, 1024, 1280), 32, G8, "COL")), id="largest_col_tile_1024x1280_8x8"),
    pytest.param(
        Cut(((1, 1, 480, 256), 16, (5, 4), "COL"), layout=RM, in_place=True), id="col_rm_480x256_5x4_in_place"
    ),
]


G4x8 = (4, 8)
LOOSE_CUT = [
    # Model perf-focus cases (feature_spec._PERF_CASES): bf16, gamma + beta bf16 ROW_MAJOR, PERF_TOLERANCE.
    pytest.param(
        Cut(((1, 1, 4096, 640), 32, G4x8), eps=1e-6, tolerance=PERF_TOLERANCE), id="perf_unet_tile_4096x640_4x8"
    ),
    pytest.param(
        Cut(((1, 1, 16384, 960), 32, G8), layout=RM, in_place=True, tolerance=PERF_TOLERANCE),
        id="perf_unet_rm_ip_16384x960",
    ),
    pytest.param(Cut(((1, 1, 16384, 1152), 32), tolerance=PERF_TOLERANCE), id="perf_refiner_dram_16384x1152"),
    pytest.param(
        Cut(((1, 1, 505, 1024), 32, "L1"), out_mem="L1_INTERLEAVED", tolerance=PERF_TOLERANCE),
        id="perf_xtts_l1_505x1024",
    ),
    pytest.param(
        Cut(((1, 1, 30720, 64), 16, (5, 4), "HS"), tolerance=PERF_TOLERANCE), id="perf_oft_hs_tile_30720x64_g16"
    ),
    # Large mean (Refinement 13): every golden placement, the hardest statistics on each.
    pytest.param(
        Cut(((1, 1, 4096, 640), 32, G8), layout=RM, in_place=True, tolerance=PERF_TOLERANCE, mean=1000.0, std=1.0),
        id="large_mean_bs_rm_ip_4096x640_mean1000",
    ),
    pytest.param(
        Cut(((1, 1, 16384, 512), 32, G8), eps=1e-6, tolerance=PERF_TOLERANCE, mean=3.0e4, std=4.0e3),
        id="large_mean_bs_tile_16384x512_mean3e4",
    ),
    pytest.param(
        Cut(((1, 1, 512, 768), 32), eps=1e-6, tolerance=PERF_TOLERANCE, mean=1000.0, std=1.0),
        id="large_mean_dram_512x768_mean1000",
    ),
    pytest.param(
        Cut(((1, 1, 512, 768), 32), eps=1e-6, tolerance=PERF_TOLERANCE, mean=3.0e4, std=4.0e3),
        id="large_mean_dram_512x768_mean3e4",
    ),
]


def _loose_entry(cut):
    """The LOOSE_CASES entry ``cut`` reproduces, or None."""
    for entry in LOOSE_CASES:
        extras = entry["extras"]
        if (
            entry["inputs"] == cut.inputs
            and entry["layout"] == cut.layout
            and entry["in_place"] == cut.in_place
            and entry["out_mem"] == cut.out_mem
            and entry["dtype"] == cut.dtype
            and entry["affine"] == cut.affine
            and extras.get("eps", 1e-5) == cut.eps
            and extras.get("tolerance") == cut.tolerance
            and extras.get("input_mean") == cut.mean
            and extras.get("input_std") == cut.std
        ):
            return entry
    return None


def test_the_loose_cut_reproduces_golden_loose_cases():
    """No device: every LOOSE_CUT case is a golden LOOSE_CASES entry, with its eps, tolerance and statistics."""
    for param in LOOSE_CUT:
        cut = param.values[0]
        assert _loose_entry(cut) is not None, f"{param.id} is not a golden LOOSE_CASES entry"


def _matches(cell, axes):
    return all(axes.get(k) == v for k, v in cell.items())


def test_the_cut_covers_every_supported_value():
    """No device: every SUPPORTED value is in some case, every case is a golden INPUTS entry in a cell the golden
    suite does not declare INVALID, and the smallest INPUTS entry and each topology's largest are in the cut."""
    cuts = [p.values[0] for p in CUT]
    seen = {axis: set() for axis in SUPPORTED}
    for cut in cuts:
        axes = cut.axes()
        assert cut.inputs in INPUTS, f"{cut.inputs} is not a golden INPUTS entry"
        bad = [cell for cell in INVALID if _matches(cell, axes)]
        assert not bad, f"{cut.inputs} sits in INVALID cell(s) {bad}"
        for axis, value in axes.items():
            assert value in SUPPORTED[axis], f"{cut.inputs}: {axis}={value!r} is not SUPPORTED"
            seen[axis].add(repr(value))
    for axis, values in SUPPORTED.items():
        missing = [v for v in values if repr(v) not in seen[axis]]
        assert not missing, f"axis {axis}: no case for {missing}"

    def topology(entry):
        if len(entry) == 2:
            return "DRAM"
        return "L1" if entry[2] == "L1" else (entry[3] if len(entry) > 3 else "BS")

    chosen = {c.inputs for c in cuts}
    assert min(INPUTS, key=lambda e: math.prod(e[0])) in chosen, "the smallest golden entry is not in the cut"
    for topo in {topology(e) for e in INPUTS}:
        entries = [e for e in INPUTS if topology(e) == topo]
        largest = max(math.prod(e[0]) for e in entries)
        assert any(
            math.prod(e[0]) == largest for e in entries if e in chosen
        ), f"the largest {topo} golden entry is not in the cut"


@pytest.mark.parametrize("cut", CUT + LOOSE_CUT)
def test_golden_cut(device, groupnorm_sc_N_1_HW_C_b_op, cut):
    inputs = cut.inputs
    shape, num_groups = inputs[0], inputs[1]
    sharded = placement_of(inputs) is not None
    C = shape[-1]
    tolerance = cut.tolerance or TOLERANCES[cut.dtype]
    large_mean = cut.mean is not None or cut.std is not None
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32)
    if large_mean:
        x = x * (cut.std if cut.std is not None else 1.0) + (cut.mean or 0.0)
    x = x.to(_TORCH_DTYPE[cut.dtype])
    gamma = beta = None
    if cut.affine in ("gamma_beta", "gamma_only"):
        gamma = torch.randn(1, 1, 1, C, dtype=torch.float32).to(_TORCH_DTYPE[cut.affine_dtype])
    if cut.affine == "gamma_beta":
        beta = torch.randn(1, 1, 1, C, dtype=torch.float32).to(_TORCH_DTYPE[cut.affine_dtype])
    expected = pytorch_groupnorm_sc_N_1_HW_C(
        x,
        num_groups,
        gamma=gamma,
        beta=beta,
        eps=cut.eps,
        compute_dtype=torch.float64 if large_mean else torch.float32,
    )

    if sharded:
        input_cfg = shard_memory_config(inputs, layout=cut.layout, dtype=cut.dtype, device=device)
    else:
        input_cfg = ttnn.L1_MEMORY_CONFIG if in_buffer_of(inputs) == "L1" else ttnn.DRAM_MEMORY_CONFIG
    kwargs = {"eps": cut.eps, "in_place": cut.in_place}
    for name, t in (("gamma", gamma), ("beta", beta)):
        if t is not None:
            kwargs[name] = create_ttnn_input_tensor(t, device, dtype=cut.affine_dtype, layout=cut.affine_layout)
    if cut.out_mem == "L1_INTERLEAVED":
        kwargs["memory_config"] = ttnn.L1_MEMORY_CONFIG
    tt_x = create_ttnn_input_tensor(x, device, dtype=cut.dtype, layout=cut.layout, memory_config=input_cfg)
    input_address = tt_x.buffer_address()

    out = _call(groupnorm_sc_N_1_HW_C_b_op, tt_x, num_groups, **kwargs)

    out_buffer = ttnn.BufferType.L1 if cut.out_mem == "L1_INTERLEAVED" else ttnn.BufferType.DRAM
    check_placement(
        input_cfg,
        input_address,
        out,
        sharded=sharded,
        in_place=cut.in_place,
        tolerance=tolerance,
        out_buffer=out_buffer,
    )
    if not cut.in_place:
        assert out.buffer_address() != input_address, "an out-of-place output must not overwrite the input"
    check_output(
        out,
        expected,
        shape=shape,
        dtype=cut.dtype,
        expected_layout=cut.layout if sharded else TILE,
        tolerance=tolerance,
    )
