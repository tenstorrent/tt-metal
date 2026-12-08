# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""split_read_size bake-off: R-grid work-split rule that accounts for the input row-read size.

opcopy/ = the op at HEAD (descriptor + kernels, untouched kernels) with a SPLIT_RULE switch in the
descriptor:  base = HEAD select_split (min busiest-core tiles, ties -> smaller k, 4-tile floor);
             cost = select_split_cost (busiest-core bytes + READ_REQUEST_BYTES * chip-wide row reads).
Variants:  base | cost | k<N> (FORCE_NUM_COL_BLOCKS=N, same kernels).
Every launch 1 and launch N output is checked bit-exact (same dtype: the zero-padded input; output_dtype
conversion: black-box ttnn.tilize_with_zero_padding on the same input).

Run:
  SR_CASES=L0,b3 SR_VARIANTS=base,cost TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
     ttnn/ttnn/operations/g6_tilize_with_zero_padding/perf_experiments/split_read_size/test_split_read_size.py
  then: ops_csv.py summary <csv> --op GenericOp --block 12 --skip-first 1  (one block per test, in order)
"""

import importlib
import os

import pytest
import importlib

torch = importlib.import_module("torch")  # experiment bench under ttnn/: no global torch import (pre-commit rule)
import ttnn

_PKG = "ttnn.operations.g6_tilize_with_zero_padding.perf_experiments.split_read_size.opcopy"
pd = importlib.import_module(_PKG + ".g6_tilize_with_zero_padding_program_descriptor")
op = importlib.import_module(_PKG + ".g6_tilize_with_zero_padding")

LAUNCHES = int(os.environ.get("SR_LAUNCHES", "12"))
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _shard(layout, grid, shape):
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


_WS = ttnn.TensorMemoryLayout.WIDTH_SHARDED
_BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED

# id -> (shape, in dtype, out dtype or None, input mc, output mc or None)
CASES = {
    "L0": ((1, 1, 1000, 512), ttnn.bfloat16, None, DRAM, None),
    "b3": ((3, 1, 315, 384), ttnn.bfloat16, None, DRAM, None),
    "r4k": ((1, 1, 4000, 512), ttnn.bfloat16, None, DRAM, None),
    "wt1094": ((17, 32, 1094), ttnn.bfloat16, None, DRAM, None),
    "w7104": ((1, 1, 100, 7104), ttnn.bfloat16, None, DRAM, None),
    "v50304": ((1, 1, 1, 50304), ttnn.bfloat16, None, DRAM, None),
    "sq1000": ((1000, 1000), ttnn.bfloat16, None, DRAM, None),
    "u98": ((98, 1024), ttnn.uint32, None, DRAM, None),
    "c1f32": ((1, 1, 1000, 512), ttnn.float32, ttnn.bfloat16, DRAM, None),
    "f32_b3": ((3, 1, 315, 384), ttnn.float32, None, DRAM, None),
    "L0_l1": ((1, 1, 1000, 512), ttnn.bfloat16, None, L1, None),
    "b3_l1": ((3, 1, 315, 384), ttnn.bfloat16, None, L1, None),
    "ws250": ((1, 1, 250, 1024), ttnn.bfloat16, None, _shard(_WS, _crs(0, 0, 7, 0), (250, 128)), DRAM),
    "L0_bs": ((1, 1, 1000, 512), ttnn.bfloat16, None, DRAM, _shard(_BS, _crs(0, 0, 3, 7), (128, 128))),
    # held-out (not used to pick READ_REQUEST_BYTES)
    "h2k1k": ((1, 1, 2048, 1024), ttnn.bfloat16, None, DRAM, None),
    "h8x100x640": ((8, 1, 100, 640), ttnn.bfloat16, None, DRAM, None),
    "h500x2048f32": ((1, 1, 500, 2048), ttnn.float32, None, DRAM, None),
    "h4x257x256": ((4, 1, 257, 256), ttnn.bfloat16, None, DRAM, None),
    "h640x768i32": ((1, 1, 640, 768), ttnn.uint32, None, DRAM, None),
    "h2x200x1536": ((2, 1, 200, 1536), ttnn.bfloat16, None, DRAM, None),
    "h64x4096": ((1, 1, 64, 4096), ttnn.bfloat16, None, DRAM, None),
    "h2k1k_l1": ((1, 1, 2048, 1024), ttnn.bfloat16, None, L1, None),
}

TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.uint32: torch.int32}
VIEW = {ttnn.bfloat16: torch.int16, ttnn.float32: torch.int32, ttnn.uint32: torch.int32}


def _input(shape, dtype):
    g = torch.Generator().manual_seed(0)
    if dtype == ttnn.bfloat16:
        return torch.randint(-32768, 32768, shape, generator=g, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    if dtype == ttnn.float32:
        # finite random floats (the fp32 -> bf16 path converts; keep NaN payloads out of the reference compare)
        return torch.randn(shape, generator=g, dtype=torch.float32)
    return torch.randint(0, 1 << 30, shape, generator=g, dtype=torch.int32)


def _zero_padded(x):
    *lead, h, w = x.shape
    out = torch.zeros(tuple(lead) + (-(-h // 32) * 32, -(-w // 32) * 32), dtype=x.dtype)
    out[..., :h, :w] = x
    return out


def _variants():
    return [v for v in os.environ.get("SR_VARIANTS", "base,cost").split(",") if v]


def _cases():
    return [c for c in os.environ.get("SR_CASES", "L0").split(",") if c]


@pytest.mark.parametrize("variant", _variants())
@pytest.mark.parametrize("case", _cases())
def test_variant(device, case, variant, monkeypatch):
    shape, dtype, out_dtype, in_mc, out_mc = CASES[case]
    pd._DESCRIPTOR_CACHE.clear()
    if variant in ("base", "cost"):
        monkeypatch.setattr(pd, "SPLIT_RULE", variant)
    else:
        assert variant.startswith("k")
        k = int(variant[1:])
        wt = -(-shape[-1] // 32)
        if wt % k:
            pytest.skip("k does not divide Wt")
        monkeypatch.setattr(pd, "FORCE_NUM_COL_BLOCKS", k)
    x = _input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_mc)
    kwargs = {}
    if out_dtype is not None:
        kwargs["output_dtype"] = out_dtype
    if out_mc is not None:
        kwargs["memory_config"] = out_mc
    if out_dtype is None:
        ref = _zero_padded(x).view(VIEW[dtype])
    else:
        r = ttnn.tilize_with_zero_padding(tt_in, use_multicore=True, **kwargs)  # black-box reference
        ref = r.cpu().to_torch_with_padded_shape().contiguous().view(VIEW[out_dtype])
        ttnn.deallocate(r)
        ttnn.synchronize_device(device)
    view = VIEW[out_dtype or dtype]
    for i in range(LAUNCHES):
        y = op.g6_tilize_with_zero_padding(tt_in, **kwargs)
        ttnn.synchronize_device(device)
        if i in (0, LAUNCHES - 1):
            got = y.cpu().to_torch_with_padded_shape().contiguous().view(view)
            got = got.reshape(ref.shape) if got.numel() == ref.numel() else got
            assert got.shape == ref.shape, f"{got.shape} vs {ref.shape}"
            assert torch.equal(got, ref), f"{case} {variant}: {(got != ref).sum().item()} mismatches"
        ttnn.deallocate(y)
    _, _, p = next(iter(pd._DESCRIPTOR_CACHE.values()))
    chunk = p["block_width_tiles"] * 32 * x.element_size()
    print(
        f"\nSRS case={case} variant={variant} k={p['num_col_blocks']} bw={p['block_width_tiles']} "
        f"chunk={chunk}B units={p['num_units']} cores={p['num_active_cores']}"
    )
