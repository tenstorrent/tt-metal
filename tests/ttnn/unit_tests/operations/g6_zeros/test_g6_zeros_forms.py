# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: every zeros call form of FLUX.2-dev and Qwen3.8-27B, plus the generic rank-1..4 /
TILE / ROW_MAJOR / omitted-memory_config forms. These forms are not in the golden suite.

Each output must equal native ttnn.zeros exactly: values (bit patterns), shape, padded shape, dtype,
layout, memory config and tensor topology. A form native fills on the device runs exactly one
program (ours); since Refinement 7 so does a form native writes from the host (ROW_MAJOR, small TILE): g6_zeros
never writes from the host. Zero volume runs none on either side.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_zeros import g6_zeros, g6_zeros_plan

_BITS = {torch.float32: torch.int32, torch.bfloat16: torch.int16}

# (shape, dtype, layout, pass memory_config)
FORMS = [
    # Qwen3.8-27B setup (rank 3, ROW_MAJOR, refused before Refinement 3)
    pytest.param((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, True, id="qwen2237_1x3x2560_rm"),
    pytest.param((8, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, True, id="qwen2239_8x3x2560_rm"),
    pytest.param((16, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, True, id="qwen2240_16x3x2560_rm"),
    # FLUX.2-dev (no memory_config)
    pytest.param((1, 24, 0, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, False, id="flux370_1x24x0x128_empty"),
    pytest.param((1, 4, 256, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, False, id="flux369_1x4x256x128_nomc"),
    # generic forms: rank 1/2/3, tile padding, small TILE (native host path), wide RM row > 16 KiB
    pytest.param((128,), ttnn.bfloat16, ttnn.TILE_LAYOUT, False, id="rank1_tile"),
    pytest.param((7,), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, False, id="rank1_rm"),
    pytest.param((3, 50), ttnn.bfloat16, ttnn.TILE_LAYOUT, False, id="rank2_tile_pad"),
    pytest.param((1, 4, 256, 100), ttnn.float32, ttnn.TILE_LAYOUT, True, id="rank4_tile_pad"),
    pytest.param((2, 64, 64), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, False, id="rank3_bf8b"),
    pytest.param((2, 1, 3, 10000), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, False, id="rank4_rm_wide_row"),
]


def _native(shape, dtype, layout, mc, device):
    kw = dict(dtype=dtype, layout=layout, device=device)
    if mc:
        kw["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    return ttnn.zeros(list(shape), **kw)


def _ours(shape, dtype, layout, mc, device):
    kw = dict(dtype=dtype, layout=layout, device=device)
    if mc:
        kw["memory_config"] = ttnn.DRAM_MEMORY_CONFIG
    return g6_zeros(list(shape), **kw)


def _assert_same_as_native(ours, ref):
    assert ours.shape == ref.shape
    assert ours.padded_shape == ref.padded_shape
    assert ours.dtype == ref.dtype
    assert ours.layout == ref.layout
    assert ours.memory_config() == ref.memory_config()
    assert ours.storage_type() == ref.storage_type()
    assert str(ours.tensor_topology()) == str(ref.tensor_topology()), (ours.tensor_topology(), ref.tensor_topology())
    a, r = ttnn.to_torch(ours), ttnn.to_torch(ref)
    assert a.dtype == r.dtype and a.shape == r.shape
    if a.numel():
        if a.dtype not in _BITS:
            a, r = a.float(), r.float()
        bits = _BITS[a.dtype]
        wrong = int((a.contiguous().view(bits) != r.contiguous().view(bits)).sum().item())
        assert wrong == 0, f"{wrong} of {a.numel()} elements differ from native"


@pytest.mark.parametrize("shape, dtype, layout, mc", FORMS)
def test_g6_zeros_form_matches_native(device, shape, dtype, layout, mc):
    _assert_same_as_native(_ours(shape, dtype, layout, mc, device), _native(shape, dtype, layout, mc, device))


@pytest.mark.parametrize("shape, dtype, layout, mc", [p for p in FORMS if "empty" not in p.id])
def test_g6_zeros_form_dirty_destination(device, shape, dtype, layout, mc):
    """The output lands on a freed range that held 1.0 everywhere and must come out all zero."""
    ttnn.deallocate(_ours(shape, dtype, layout, mc, device))  # builds the program first
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    dirty = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(torch.ones(tuple(shape), dtype=torch_dtype), dtype=dtype, layout=layout), dirty
    )
    address = dirty.buffer_address()
    ttnn.deallocate(dirty)
    output = _ours(shape, dtype, layout, mc, device)
    assert output.buffer_address() == address, "output did not reuse the poisoned range; case is vacuous"
    actual = ttnn.to_torch(output).float()
    assert int((actual.view(torch.int32) != 0).sum().item()) == 0


@pytest.mark.parametrize(
    "shape, dtype, layout, programs",
    [
        # Refinement 4: native writes these from the host -> no program on either side
        pytest.param((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 0, id="qwen2237_no_program"),
        pytest.param((8, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 0, id="qwen2239_no_program"),
        pytest.param((16, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 0, id="qwen2240_no_program"),
        pytest.param((1, 1, 480, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, 0, id="tile_below_gate_no_program"),
        pytest.param((1, 24, 0, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, 0, id="empty_no_program"),
        # native fills these on the device -> exactly one program (ours)
        pytest.param((1, 1, 512, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, 1, id="tile_at_gate_one_program"),
        pytest.param((1, 4, 256, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, 1, id="flux369_one_program"),
        pytest.param((2, 64, 64), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, 1, id="bf8b_small_one_program"),
    ],
)
def test_g6_zeros_form_program_count(device, shape, dtype, layout, programs):
    device.enable_program_cache()
    device.clear_program_cache()
    before = device.num_program_cache_entries()
    _ours(shape, dtype, layout, False, device)
    # Refinement 7: ours writes every non-empty device output with one program (no host write)
    ours_programs = 0 if 0 in shape else 1
    assert device.num_program_cache_entries() - before == ours_programs
    # native launches the same number of programs for the form
    device.clear_program_cache()
    before = device.num_program_cache_entries()
    _native(shape, dtype, layout, False, device)
    assert device.num_program_cache_entries() - before == programs
    assert (g6_zeros_plan(shape, dtype, device, layout)["cores_used"] > 0) == bool(ours_programs)
