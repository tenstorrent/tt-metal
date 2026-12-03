# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""NaN-dense bit-exact check of the bfloat8_b TILE -> ROW_MAJOR path (perf experiment nan_scan_two_riscs).

Runs g6_to_layout (with the kernel folder the p4 plugin points at, G6_P4_KERNELS) on bfloat8_b inputs whose
0xFF groups hold NaN / inf / zero datums in every lane, at several densities (1 % specials up to every datum
NaN, which overflows every NaN list), on interleaved (L1, DRAM; 1- and 2-block cores, partial tile-rows,
one tile column) and sharded (height, block; partial last shard) inputs, and compares every output bit with
the host's rendering (ttnn.to_torch of the host-packed bfloat8_b tensor).

    PYTHONPATH=$PWD:$PWD/<p4_coordinator dir> G6_P4_KERNELS=<kernel dir> \\
        scripts/run_safe_pytest.sh --run-all <this file> -p p4_plugin
"""

import pytest

torch = pytest.importorskip("torch")
import ttnn

from ttnn.operations.g6_to_layout import g6_to_layout

pytestmark = pytest.mark.use_module_device

# NaN payloads (quiet / signaling, both signs; some survive the bfp8 packing as NaN, some become inf),
# +-inf, zeros, a subnormal, and a large finite value (sets a 0xFE / 0xFF-adjacent exponent).
SPECIALS = (0x7FC1, 0xFFC1, 0x7FC0, 0xFFFF, 0x7FA0, 0x7F90, 0x7F81, 0x7F80, 0xFF80, 0x8000, 0x0000, 0x0001, 0x7F7F)


def _signed16(b):
    return b - 0x10000 if b >= 0x8000 else b


def _input(shape, fraction, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.bfloat16, generator=g)
    if fraction <= 0:
        return x
    flat = x.reshape(-1).view(torch.int16)
    if fraction >= 1.0:
        flat[:] = _signed16(0x7FC1)
        return x
    count = max(1, int(flat.numel() * fraction))
    pos = torch.randint(0, flat.numel(), (count,), generator=g)
    table = torch.tensor([_signed16(b) for b in SPECIALS], dtype=torch.int16)
    flat[pos] = table[torch.randint(0, len(SPECIALS), (count,), generator=g)]
    # Whole groups of 16 NaN datums in a few places (dense groups, every lane).
    rows = x.reshape(-1, shape[-1]).view(torch.int16)
    for r in range(0, rows.shape[0], 7):
        c0 = (r * 16) % max(16, shape[-1] - 15)
        c0 -= c0 % 16
        rows[r, c0 : c0 + 16] = _signed16(0x7FC1 if r % 2 else 0xFFC0)
    return x


def _host_rendering(values):
    packed = ttnn.from_torch(values, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(packed).to(torch.bfloat16).reshape(values.shape)


def _bits(t):
    return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _shard_cfg(layout, grid, shard_shape):
    ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in grid])
    spec = ttnn.ShardSpec(ranges, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, spec)


L1I = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
DRAMI = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
HS = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
BS = ttnn.TensorMemoryLayout.BLOCK_SHARDED

# (id, shape, input memory config builder, output memory config)
CONFIGS = [
    ("c29_l1", (1, 32, 64, 256), lambda: L1I, ttnn.L1_MEMORY_CONFIG),
    ("c43_l1", (1, 128, 256, 32), lambda: L1I, None),
    ("partial_rows_dram", (1, 3, 40, 96), lambda: DRAMI, None),
    ("wide_dram", (1, 1, 64, 2048), lambda: DRAMI, None),
    ("many_blocks_l1", (1, 4, 1024, 64), lambda: L1I, None),
    (
        "c37_hs",
        (1, 64, 128, 256),
        lambda: _shard_cfg(HS, [((0, 0), (10, 6)), ((0, 7), (8, 7))], (96, 256)),
        ttnn.L1_MEMORY_CONFIG,
    ),
    (
        "c48_hs",
        (1, 64, 128, 128),
        lambda: _shard_cfg(HS, [((0, 0), (10, 6)), ((0, 7), (8, 7))], (96, 128)),
        ttnn.L1_MEMORY_CONFIG,
    ),
    ("c20_bs", (1, 1, 1, 256), lambda: _shard_cfg(BS, [((0, 0), (7, 0))], (32, 32)), ttnn.L1_MEMORY_CONFIG),
]
FRACTIONS = [0.0, 0.01, 0.3, 1.0]


@pytest.mark.parametrize("fraction", FRACTIONS, ids=lambda f: f"f{f}")
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c[0])
def test_nan_dense(device, cfg, fraction):
    _, shape, in_mem, out_mem = cfg
    x = _input(shape, fraction, seed=hash((shape, fraction)) & 0xFFFF)
    expected = _host_rendering(x)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mem())
    kwargs = {} if out_mem is None else {"memory_config": out_mem}
    out = g6_to_layout(t, ttnn.ROW_MAJOR_LAYOUT, **kwargs)
    actual = ttnn.to_torch(out).reshape(shape).to(torch.bfloat16)
    differ = _bits(actual) != _bits(expected)
    count = int(differ.sum())
    nan_expected = int(torch.isnan(expected).sum())
    if count:
        idx = tuple(int(i) for i in differ.nonzero()[0])
        pytest.fail(
            f"{count} of {differ.numel()} differ (expected NaNs {nan_expected}); first {idx}: "
            f"got 0x{int(_bits(actual)[idx]):04X} want 0x{int(_bits(expected)[idx]):04X}"
        )
    print(f"NAN_DENSE_OK {cfg[0]} f={fraction} nans={nan_expected}")
