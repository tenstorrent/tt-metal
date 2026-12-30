# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# Data-movement ops that convert FLOAT32 to BFLOAT16 on device must round to nearest instead of
# truncating toward zero. The packer rounds ties away from zero; moreh_arange rounds ties to even.

import pytest
import torch
import ttnn

SHAPE = (1, 1, 256, 256)
NUM_CORES = 8


def _fp32_input():
    g = torch.Generator().manual_seed(0)
    n = SHAPE[-2] * SHAPE[-1]
    mantissa = torch.randint(0, 1 << 23, (n,), generator=g, dtype=torch.int64)
    exponent = torch.randint(127 - 20, 127 + 21, (n,), generator=g, dtype=torch.int64)
    sign = torch.randint(0, 2, (n,), generator=g, dtype=torch.int64)
    x = ((sign << 31) | (exponent << 23) | mantissa).to(torch.int32).view(torch.float32).reshape(SHAPE)
    x[0, 0, 0, :12] = torch.tensor(
        [257.0, 369.0, 1 + 2**-8, 4.140625, -257.0, -4.140625, 0.1, 1 / 3, 519.0, 65535.0, 2.7182817, -0.1]
    )
    # Near-max finite values whose round-to-nearest result overflows to inf (old truncation kept bf16-max).
    x.view(torch.int32)[0, 0, 0, 12:14] = torch.tensor([0x7F7F8000, 0x7F7FFFFF], dtype=torch.int32)
    return x


def _height_sharded(device):
    return ttnn.create_sharded_memory_config(
        SHAPE, core_grid=ttnn.CoreGrid(y=1, x=NUM_CORES), strategy=ttnn.ShardStrategy.HEIGHT
    )


def _convert(op, x, device):
    t = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    if op == "clone":
        return ttnn.clone(t, dtype=ttnn.bfloat16)
    if op == "clone_l1":
        return ttnn.clone(t, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
    if op in ("copy_dram", "copy_l1"):
        mem = ttnn.DRAM_MEMORY_CONFIG if op == "copy_dram" else ttnn.L1_MEMORY_CONFIG
        out = ttnn.from_torch(
            torch.zeros(SHAPE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem
        )
        ttnn.copy(t, out)
        return out
    if op == "typecast":
        return ttnn.experimental.typecast(t, ttnn.bfloat16)
    if op == "copy_sharded":
        sharded_in = ttnn.to_memory_config(t, _height_sharded(device))
        out = ttnn.from_torch(
            torch.zeros(SHAPE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_height_sharded(device),
        )
        ttnn.copy(sharded_in, out)
        return out
    if op == "to_memory_config":
        return ttnn.to_memory_config(t, _height_sharded(device), dtype=ttnn.bfloat16)
    if op == "to_memory_config_same":
        # Same memory config + dtype change must still convert (not hit the no-op fast path).
        return ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16)
    if op == "interleaved_to_sharded":
        return ttnn.interleaved_to_sharded(t, _height_sharded(device), ttnn.bfloat16)
    if op == "sharded_to_interleaved":
        sharded = ttnn.to_memory_config(t, _height_sharded(device))
        return ttnn.sharded_to_interleaved(sharded, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16)
    if op in ("interleaved_to_sharded_partial", "sharded_to_interleaved_partial"):
        num_slices = 2
        slice_h = SHAPE[-2] // num_slices
        shard_shape = [slice_h // 4, SHAPE[-1]]
        out = ttnn.from_torch(torch.zeros(SHAPE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        for i in range(num_slices):
            to_bf16_here = op == "interleaved_to_sharded_partial"
            sliced = ttnn.interleaved_to_sharded_partial(
                t,
                (4, 1),
                shard_shape,
                num_slices,
                i,
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
                output_dtype=ttnn.bfloat16 if to_bf16_here else None,
            )
            ttnn.sharded_to_interleaved_partial(
                sliced,
                out,
                num_slices,
                i,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                output_dtype=ttnn.bfloat16,
            )
        return out
    raise ValueError(op)


def _to_bf16_ties_away(x):
    bits = (x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF) + 0x8000
    bits = (bits & 0xFFFF0000) - ((bits & 0x80000000) << 1)
    return bits.to(torch.int32).view(torch.float32).to(torch.bfloat16)


@pytest.mark.parametrize(
    "op",
    [
        "clone",
        "clone_l1",
        "copy_dram",
        "copy_l1",
        "to_memory_config",
        "to_memory_config_same",
        "interleaved_to_sharded",
        "sharded_to_interleaved",
        "interleaved_to_sharded_partial",
        "sharded_to_interleaved_partial",
    ],
)
def test_fp32_to_bf16_datacopy_rounds_ties_away(device, op):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("fp32->bf16 32-bit-DEST rounding is WH/BH only; the Quasar path is unchanged")
    x = _fp32_input()
    expected = _to_bf16_ties_away(x)
    got = ttnn.to_torch(_convert(op, x, device))
    assert got.dtype == torch.bfloat16
    mismatches = int((got != expected).sum())
    assert mismatches == 0, f"{op}: {mismatches} of {x.numel()} values differ from round-to-nearest (ties away)"
    ties = (x.view(torch.int32) & 0xFFFF) == 0x8000
    assert torch.equal(got[~ties], x.to(torch.bfloat16)[~ties])


# clone forces the 32-bit DEST for fp32->bf16 even when the user passes fp32_dest_acc_en=False,
# so the packer still rounds instead of the unpacker truncating.
def test_clone_fp32_to_bf16_rounds_ignoring_fp32_dest_acc_en_false(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("fp32->bf16 32-bit-DEST rounding is WH/BH only; the Quasar path is unchanged")
    x = _fp32_input()
    expected = _to_bf16_ties_away(x)
    cfg = ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=False)
    t = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.clone(t, dtype=ttnn.bfloat16, compute_kernel_config=cfg))
    assert int((got != expected).sum()) == 0, "clone ignored the forced 32-bit DEST and truncated"


# experimental.typecast routes through prim::copy; a sharded->sharded copy hits SameMemoryConfig.
# Compare only non-tie values so the check is independent of the packer's tie direction.
@pytest.mark.parametrize("op", ["typecast", "copy_sharded"])
def test_fp32_to_bf16_extra_paths_round_to_nearest(device, op):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("fp32->bf16 32-bit-DEST rounding is WH/BH only; the Quasar path is unchanged")
    x = _fp32_input()
    expected = _to_bf16_ties_away(x)
    nonties = (x.view(torch.int32) & 0xFFFF) != 0x8000
    got = ttnn.to_torch(_convert(op, x, device))
    assert got.dtype == torch.bfloat16
    assert torch.equal(got[nonties], expected[nonties]), f"{op} truncated fp32->bf16 instead of rounding"


# Behaviour change: the 32-bit DEST packer narrows NaN->inf and -0.0->+0.0; the pre-PR 16-bit-DEST
# path truncated and kept NaN/-0.0. inf/-inf pass through unchanged either way.
def _clone_special(device, vals):
    x = torch.zeros(SHAPE, dtype=torch.float32)
    x[0, 0, 0, : len(vals)] = torch.tensor(vals)
    return ttnn.to_torch(_convert("clone", x, device))[0, 0, 0, : len(vals)].float()


def test_fp32_to_bf16_datacopy_inf_passthrough(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("fp32->bf16 32-bit-DEST rounding is WH/BH only; the Quasar path is unchanged")
    got = _clone_special(device, [float("inf"), -float("inf")])
    assert torch.equal(got, torch.tensor([float("inf"), -float("inf")]))


# The 32-bit-DEST packer has no bf16 subnormals: a result below the bf16 min-normal (2**-126) flushes
# to +0.0 even for a negative input, while the min-normal itself is preserved.
def test_fp32_to_bf16_datacopy_flushes_subnormal_results(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("fp32->bf16 32-bit-DEST rounding is WH/BH only; the Quasar path is unchanged")
    got = _clone_special(device, [2.0**-126, 2.0**-127, 2.0**-130, -(2.0**-130), 2.0**-140])
    assert got[0].item() == 2.0**-126, "bf16 min-normal must be preserved"
    flushed = got[1:]
    assert torch.equal(flushed, torch.zeros_like(flushed)), "subnormal results must flush to zero"
    assert not torch.signbit(flushed).any().item(), "flushed subnormals must be +0.0"


# Pin the torch-correct result (NaN stays NaN, -0.0 stays -0.0) so a future packer/SFPU fix surfaces
# as a loud XPASS instead of being frozen as inf.
@pytest.mark.xfail(reason="on-device fp32->bf16 narrows NaN->inf and -0.0->+0.0 via the packer", strict=True)
def test_fp32_to_bf16_datacopy_nan_and_neg_zero_match_torch(device):
    if device.arch() == ttnn.device.Arch.QUASAR:
        pytest.skip("fp32->bf16 32-bit-DEST rounding is WH/BH only; the Quasar path is unchanged")
    got = _clone_special(device, [float("nan"), -0.0])
    assert torch.isnan(got[0]).item(), "NaN input must stay NaN"
    assert got[1].item() == 0.0 and torch.signbit(got[1]).item(), "-0.0 input must stay -0.0"


# The 32-bit-DEST guard is keyed on fp32 -> bf16 only; other conversions stay lossless.
@pytest.mark.parametrize("src, dst", [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.float32)])
def test_clone_non_fp32_to_bf16_conversion_unchanged(device, src, dst):
    x = _fp32_input()
    src_t = x.to(torch.bfloat16) if src == ttnn.bfloat16 else x
    t = ttnn.from_torch(src_t, dtype=src, layout=ttnn.TILE_LAYOUT, device=device)
    got = ttnn.to_torch(ttnn.clone(t, dtype=dst))
    assert torch.equal(got, ttnn.to_torch(t).to(got.dtype))


@pytest.mark.parametrize("start, end, step", [(0, 2000, 3), (0.1, 0.5, 0.1), (0, 1, 1 / 3), (257, 385, 2)])
@pytest.mark.parametrize("untilize_out", [False, True])
def test_moreh_arange_bf16_rounds_to_nearest_even(device, start, end, step, untilize_out):
    ref = torch.arange(start, end, step, dtype=torch.float32)
    got = ttnn.to_torch(
        ttnn.moreh_arange(start, end, step, device, dtype=ttnn.bfloat16, untilize_out=untilize_out)
    ).flatten()
    assert got.numel() >= ref.numel(), f"moreh_arange produced {got.numel()} elements, expected >= {ref.numel()}"
    assert torch.equal(got[: ref.numel()], ref.to(torch.bfloat16))
