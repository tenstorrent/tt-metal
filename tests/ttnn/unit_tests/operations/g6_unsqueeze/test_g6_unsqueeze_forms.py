# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: every axis and every call form of FLUX.2-dev, compared against native ttnn.unsqueeze.

For every form: same shape, padded shape, dtype, layout, memory config and bytes as native. Where native
returns a view (same buffer, no program), the op returns a view of the same buffer and builds no program.
Shapes are the model's own forms (flux_scen.json), the largest ROW_MAJOR rank-4 ones scaled down in their
leading dims (the view does not depend on them).
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_unsqueeze import g6_unsqueeze

F32, BF16 = ttnn.float32, ttnn.bfloat16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (shape, dim, dtype, layout) — FLUX.2-dev forms, then the other positions/ranks the refinement names.
VIEW_FORMS = [
    ((512,), 0, F32, TILE),
    ((64,), 0, F32, TILE),
    ((196,), 0, F32, TILE),
    ((185,), 0, F32, TILE),
    ((1, 512, 3072), 1, BF16, TILE),
    ((1, 512, 128), 1, BF16, TILE),
    ((1, 256, 128), 1, BF16, TILE),
    ((1, 256, 3072), 0, BF16, TILE),
    ((1, 2304, 3072), 0, BF16, TILE),
    ((1, 256, 6144), 0, BF16, TILE),
    ((1, 64, 128, 32), 0, BF16, RM),
    ((1, 64, 128, 256), 0, BF16, RM),
    ((1, 8, 64, 128), 0, BF16, RM),
    # other positions / ranks / leading dims
    ((1, 512), 0, F32, TILE),
    ((1, 512), 1, F32, TILE),
    ((1, 512), -2, F32, TILE),
    ((1, 512), -3, F32, TILE),
    ((3, 5, 64), 0, BF16, TILE),
    ((3, 5, 64), 2, BF16, RM),
    ((2, 3, 64, 96), 2, F32, TILE),
    ((2, 3, 64, 96), 3, BF16, RM),
    ((2, 3, 64, 96), -5, BF16, TILE),
    ((1, 1, 1, 1), 4, F32, TILE),
]

PROGRAM_FORMS = [
    ((1, 1, 1, 512), 4, F32, TILE),  # rank 4 -> 5, new last axis
    ((1, 1, 70), -1, F32, TILE),
    ((7,), 1, F32, TILE),  # rank 1 -> 2, new last axis
]


def _make(shape, dtype, layout, device, memory_config):
    torch.manual_seed(7)
    x = torch.randn(shape, dtype=torch.float32)
    if dtype == BF16:
        x = x.to(torch.bfloat16)
    return x, ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _assert_matches_native(out, ref, tt_x):
    assert tuple(out.shape) == tuple(ref.shape)
    assert tuple(out.padded_shape) == tuple(ref.padded_shape)
    assert out.dtype == ref.dtype and out.layout == ref.layout
    assert out.memory_config() == ref.memory_config()
    got, want = ttnn.to_torch(out), ttnn.to_torch(ref)
    assert got.dtype == want.dtype and torch.equal(
        got.contiguous().view(torch.int16 if got.dtype == torch.bfloat16 else torch.int32),
        want.contiguous().view(torch.int16 if want.dtype == torch.bfloat16 else torch.int32),
    )


@pytest.mark.parametrize("buffer", ["dram", "l1"])
@pytest.mark.parametrize(
    "shape,dim,dtype,layout",
    VIEW_FORMS,
    ids=[f"{list(f[0])}-d{f[1]}-{f[2]}-{f[3]}".replace(" ", "") for f in VIEW_FORMS],
)
def test_view_forms(device, shape, dim, dtype, layout, buffer):
    mc = ttnn.L1_MEMORY_CONFIG if buffer == "l1" else ttnn.DRAM_MEMORY_CONFIG
    x, tt_x = _make(shape, dtype, layout, device, mc)
    ref = ttnn.unsqueeze(tt_x, dim)
    assert ref.buffer_address() == tt_x.buffer_address(), "native is not a view here: form list is wrong"
    built = device.num_program_cache_entries()
    out = g6_unsqueeze(tt_x, dim)
    assert device.num_program_cache_entries() == built, "a view form built a program"
    assert out.buffer_address() == tt_x.buffer_address(), "a view form did not return a view of the input"
    _assert_matches_native(out, ref, tt_x)
    assert torch.equal(ttnn.to_torch(out), torch.unsqueeze(x, dim))


@pytest.mark.parametrize(
    "shape,dim,dtype,layout", PROGRAM_FORMS, ids=["rank4_dim4", "rank3_dim-1_ragged", "rank1_dim1"]
)
def test_program_forms(device, shape, dim, dtype, layout):
    x, tt_x = _make(shape, dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    ref = ttnn.unsqueeze(tt_x, dim)
    out = g6_unsqueeze(tt_x, dim)
    assert out.buffer_address() != tt_x.buffer_address()
    _assert_matches_native(out, ref, tt_x)
    assert torch.equal(ttnn.to_torch(out).view(torch.int32), torch.unsqueeze(x, dim).view(torch.int32))
