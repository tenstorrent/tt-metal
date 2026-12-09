# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for gen_empty (immutable spec — do not modify).

gen_empty(shape, *, dtype, layout, device, memory_config) returns a newly
allocated device tensor of the given per-device shape, dtype, layout and
memory configuration on every device of `device`; content unspecified; no
device program is launched.

The op's TOLERANCES entry is ("metadata", None) (eval/golden_tests/gen_empty/
helpers.py): no value is compared (PCC / RMS of an unspecified buffer is
noise). Each case checks logical shape, dtype, layout, memory configuration
(buffer type, memory layout, shard grid / shape / orientation), device
storage on every device tensor, and that no program-cache entry was created
(zero programs launched).

Cases are the 11 production calls of feature_spec.INPUTS plus the cases the
spec's rules require (new storage, repeat, malformed requests) — BB-22.
Cells outside the op's current SUPPORTED (out_scheme "width_sharded" in
Phase 0) must be refused with a support refusal and xfail here; once
supported they must pass.
"""

import pytest
import torch

import ttnn
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.gen_empty import gen_empty

torch.manual_seed(42)  # the op has no random input; kept for suite uniformity

_DRAM = ttnn.DRAM_MEMORY_CONFIG


def _width_sharded_l1(shard_shape):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
            list(shard_shape),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


WIDTH_SHARDED_L1 = _width_sharded_l1((32, 512))

# The 11 production cases (id, shape, memory_config).
CASES = [
    ("c1", (1, 1, 1, 5120), _DRAM),
    ("c2", (1, 1, 1, 1280), _DRAM),
    ("c3", (1, 1, 32, 20480), WIDTH_SHARDED_L1),
    ("c4", (1, 8, 1, 1280), _DRAM),
    ("c5", (1, 1, 8, 1280), _DRAM),
    ("c6", (1, 8, 1, 5120), _DRAM),
    ("c7", (1, 1, 8, 5120), _DRAM),
    ("c8", (1, 16, 1, 5120), _DRAM),
    ("c9", (1, 16, 1, 1280), _DRAM),
    ("c10", (1, 1, 16, 5120), _DRAM),
    ("c11", (1, 1, 16, 1280), _DRAM),
]
CASE_BY_ID = {c[0]: c for c in CASES}


# --- reference ---------------------------------------------------------------


def torch_reference(shape):
    """torch.empty: fixes shape and dtype only; values never compared."""
    return torch.empty(tuple(shape), dtype=torch.bfloat16)


def device_tensors(t):
    try:
        parts = ttnn.get_device_tensors(t)
    except Exception:  # noqa: BLE001 — single-device tensor
        return [t]
    return list(parts) if parts else [t]


def call_op(shape, memory_config, device):
    return gen_empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def call_or_xfail(shape, memory_config, device):
    try:
        return call_op(shape, memory_config, device)
    except SupportRefusal as exc:
        pytest.xfail(f"outside current SUPPORTED: {exc}")


def check_memory_config(got, want):
    assert got.buffer_type == want.buffer_type, (got.buffer_type, want.buffer_type)
    assert got.memory_layout == want.memory_layout, (got.memory_layout, want.memory_layout)
    if want.shard_spec is not None:
        gs, ws = got.shard_spec, want.shard_spec
        assert gs is not None, "output lost its shard spec"
        assert gs.grid == ws.grid, (gs.grid, ws.grid)
        assert list(gs.shape) == list(ws.shape), (gs.shape, ws.shape)
        assert gs.orientation == ws.orientation, (gs.orientation, ws.orientation)


def check_metadata(out, shape, memory_config):
    expected = torch_reference(shape)
    assert isinstance(out, ttnn.Tensor)
    for part in [out] + device_tensors(out):
        assert tuple(part.shape) == tuple(expected.shape), (tuple(part.shape), tuple(expected.shape))
        assert part.dtype == ttnn.bfloat16
        assert part.layout == ttnn.TILE_LAYOUT
        assert ttnn.is_tensor_storage_on_device(part)
        check_memory_config(part.memory_config(), memory_config)


# --- production cases ---------------------------------------------------------


@pytest.mark.parametrize("case_id", [c[0] for c in CASES])
def test_gen_empty(device, case_id):
    _, shape, memory_config = CASE_BY_ID[case_id]
    n_programs = device.num_program_cache_entries()
    out = call_or_xfail(shape, memory_config, device)
    check_metadata(out, shape, memory_config)
    # Zero programs: an allocation creates no program-cache entry.
    assert device.num_program_cache_entries() == n_programs, "gen_empty launched a device program"
    ttnn.deallocate(out)


@pytest.mark.parametrize("shape_as", [list, tuple])
def test_gen_empty_shape_list_or_tuple(device, shape_as):
    shape = (1, 1, 1, 5120)
    out = call_op(shape_as(shape), _DRAM, device)
    check_metadata(out, shape, _DRAM)
    ttnn.deallocate(out)


# --- rule-required cases --------------------------------------------------------


def test_gen_empty_new_storage(device):
    """Rule 3: three live results have pairwise distinct buffers on every device,
    and a host write into the first leaves the others unchanged."""
    shape = (1, 1, 1, 5120)
    outs = [call_op(shape, _DRAM, device) for _ in range(3)]
    for out in outs:
        check_metadata(out, shape, _DRAM)
    addresses = [[p.buffer_address() for p in device_tensors(o)] for o in outs]
    for dev in range(len(addresses[0])):
        per_device = [a[dev] for a in addresses]
        assert len(set(per_device)) == 3, f"device {dev}: buffers shared {per_device}"

    def bits(t):
        return [ttnn.to_torch(p).contiguous().view(torch.int16).reshape(-1) for p in device_tensors(t)]

    before = [bits(o) for o in outs[1:]]
    pattern = torch.full(shape, 3.0, dtype=torch.bfloat16)
    host = ttnn.from_torch(pattern, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn.copy_host_to_device_tensor(host, outs[0])
    for words in bits(outs[0]):
        assert torch.equal(words, pattern.contiguous().view(torch.int16).reshape(-1)), "write did not land"
    for old, out in zip(before, outs[1:]):
        for a, b in zip(old, bits(out)):
            assert torch.equal(a, b), "a write into one result changed another"
    for out in outs:
        ttnn.deallocate(out)


@pytest.mark.parametrize("case_id", ["c1", "c3"])
def test_gen_empty_repeat(device, case_id):
    """BB-06: identical shape, dtype, layout and memory configuration on every run."""
    _, shape, memory_config = CASE_BY_ID[case_id]
    seen = []
    for _ in range(2):
        out = call_or_xfail(shape, memory_config, device)
        check_metadata(out, shape, memory_config)
        seen.append((tuple(out.shape), out.dtype, out.layout, out.memory_config()))
        ttnn.deallocate(out)
    assert seen[0][:3] == seen[1][:3]
    check_memory_config(seen[1][3], seen[0][3])


MALFORMED = {
    "rank3": dict(shape=(1, 1, 5120), memory_config=_DRAM),
    "zero_dim": dict(shape=(1, 0, 1, 5120), memory_config=_DRAM),
    "l1_interleaved": dict(shape=(1, 1, 1, 5120), memory_config=ttnn.L1_MEMORY_CONFIG),
    "shard_not_covering": dict(shape=(1, 1, 32, 20480), memory_config=_width_sharded_l1((32, 256))),
    "shard_height_wrong": dict(shape=(1, 1, 32, 20480), memory_config=_width_sharded_l1((64, 512))),
}


@pytest.mark.parametrize("kind", list(MALFORMED))
def test_gen_empty_malformed_refused(device, kind, expect_error):
    """Validation: ValueError / RuntimeError, before (and not) a support refusal."""
    req = MALFORMED[kind]
    with expect_error((ValueError, RuntimeError), "") as info:  # any message: the op words it
        call_op(req["shape"], req["memory_config"], device)
    assert not isinstance(info.value, SupportRefusal), f"{kind}: got a support refusal, expected ValueError"


def test_gen_empty_bad_device_refused(expect_error):
    with expect_error((ValueError, RuntimeError), "") as info:  # any message: the op words it
        call_op((1, 1, 1, 5120), _DRAM, None)
    assert not isinstance(info.value, SupportRefusal)
