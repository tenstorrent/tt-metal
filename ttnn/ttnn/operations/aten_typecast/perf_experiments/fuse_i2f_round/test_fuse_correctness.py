# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fuse_i2f_round correctness gate (device): every variant vs torch, compute-only bench (64 cores, sharded L1).

int32 -> bfloat16 (exact, bit-equal to torch x.to(torch.bfloat16)):
  binade sweep  for every binade 2^e (e = 0..30): all 256 bf16-grid points x 9 low offsets (0, 1, half-1, half,
                half+1, step-1, quarter, 3 quarter, half+fp32-ulp): every bf16 tie, its neighbours, the fp32 ties that
                create a bf16 tie (the double-rounding cases where one direct rounding would differ), both signs
  specials      0, +-1, INT_MIN, INT_MIN+1, INT_MAX, +-(2^24 + 2^16 + 1), +-(2^31 - 64), ...
  random        uniform over the full int32 range
int32 -> float8_e4m3fn (exact on every integer in [-464, 464]; |v| > 464 is NaN in torch: behaviour reported):
  every integer in [-600, 600], specials (INT_MIN, INT_MAX, +-2^22 +- 1, +-2^23, +-2^24, ...), random full range.
Block sizes 1 and 4 (one chain per core, DEST groups of 1 / 4 tiles). Results -> results/correctness_*.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
import fuse_bench  # noqa: E402

RESULTS = Path(__file__).parent / "results"
NUM_CORES = 64
TILE_ELEMS = 1024


def _pad(v: np.ndarray, multiple: int) -> np.ndarray:
    pad = (-len(v)) % multiple
    return np.concatenate([v, np.zeros(pad, dtype=np.int64)])


def _bf16_inputs(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vals = []
    for e in range(0, 31):
        base = 1 << e
        step = max(1, base >> 7)  # bf16 ulp in this binade (8 significant bits)
        half = step >> 1
        ulp32 = max(1, base >> 23)  # fp32 ulp in this binade
        m = np.arange(0, 256, dtype=np.int64)[:, None]
        low = np.array(
            [0, 1, half - 1, half, half + 1, step - 1, step >> 2, 3 * (step >> 2), half + ulp32 // 2], dtype=np.int64
        )[None, :]
        vals.append((base + m * step + low).reshape(-1))
    v = np.concatenate(vals)
    v = v[(v >= 0) & (v < (1 << 31))]
    specials = np.array(
        [
            0,
            1,
            -1,
            -(1 << 31),
            -(1 << 31) + 1,
            (1 << 31) - 1,
            (1 << 31) - 64,
            -(1 << 31) + 64,
            (1 << 31) - 65,
            (1 << 24) + (1 << 16) + 1,
            -((1 << 24) + (1 << 16) + 1),
            257,
            -257,
            258,
            -258,
            (1 << 30) + (1 << 22),
            (1 << 30) + (1 << 22) + 64,
            (1 << 30) + (1 << 22) + 63,
            16777217,
            -16777217,
        ],
        dtype=np.int64,
    )
    r = rng.integers(-(1 << 31), (1 << 31), 256 * TILE_ELEMS, dtype=np.int64)
    v = np.concatenate([v, -v, specials, r])
    return _pad(v, NUM_CORES * TILE_ELEMS * 4).astype(np.int32)


def _e4m3_inputs(seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dense = np.arange(-600, 601, dtype=np.int64)
    specials = np.array(
        [
            -(1 << 31),
            -(1 << 31) + 1,
            (1 << 31) - 1,
            (1 << 22) - 1,
            1 << 22,
            (1 << 22) + 1,
            1 << 23,
            (1 << 23) + 464,
            1 << 24,
            (1 << 30),
            0x34C00000,
            -0x4B400000,
            0x34BFFE30,
            0x34C001D0,
            0x34C001D1,
            0x7FFFFE30,
        ],
        dtype=np.int64,
    )
    r = rng.integers(-(1 << 31), (1 << 31), 64 * TILE_ELEMS, dtype=np.int64)
    small = rng.integers(-464, 465, 64 * TILE_ELEMS, dtype=np.int64)
    v = np.concatenate([dense, specials, -specials, r, small])
    return _pad(v, NUM_CORES * TILE_ELEMS * 4).astype(np.int32)


def _bf16_bits(t: torch.Tensor) -> np.ndarray:
    import torch  # local: no module-level torch import under ttnn/

    return t.contiguous().view(torch.int16).numpy().astype(np.uint16)


def _run(device, v: np.ndarray, variant: str, dst: str, block_tiles: int) -> torch.Tensor:
    import torch  # local: no module-level torch import under ttnn/

    x = torch.from_numpy(v.copy()).reshape(-1, 32)
    out = fuse_bench.run_bench(x, device, variant=variant, dst=dst, num_cores=NUM_CORES, block_tiles=block_tiles)
    return ttnn.to_torch(out).reshape(-1)


@pytest.mark.parametrize("block_tiles", [1, 4])
@pytest.mark.parametrize("variant", list(fuse_bench.BY_DST["bfloat16"]))
def test_i2f_bf16(device, variant, block_tiles):
    import torch  # local: no module-level torch import under ttnn/

    v = _bf16_inputs()
    x = torch.from_numpy(v.copy())
    ref = _bf16_bits(x.to(torch.bfloat16))
    got = _bf16_bits(_run(device, v, variant, "bfloat16", block_tiles))
    bad = got != ref
    report = {
        "variant": variant,
        "recipe": "i2f_rne_bf16",
        "block_tiles": block_tiles,
        "n": int(len(v)),
        "mismatch": int(bad.sum()),
        "int_min_ok": bool((got[v == -(1 << 31)] == ref[v == -(1 << 31)]).all()),
        "examples": [
            f"{int(a)}->{int(g):04x} (torch {int(r):04x})" for a, g, r in zip(v[bad][:8], got[bad][:8], ref[bad][:8])
        ],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"correctness_bf16_{variant}_b{block_tiles}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    if variant in fuse_bench.EXACT_CLAIMED:
        assert report["mismatch"] == 0, report


@pytest.mark.parametrize("block_tiles", [1, 4])
@pytest.mark.parametrize("variant", list(fuse_bench.BY_DST["float8_e4m3fn"]))
def test_i2f_e4m3(device, variant, block_tiles):
    import torch  # local: no module-level torch import under ttnn/

    v = _e4m3_inputs()
    x = torch.from_numpy(v.copy())
    ref = x.to(torch.float8_e4m3fn).to(torch.float32).numpy()
    got_t = _run(device, v, variant, "float8_e4m3fn", block_tiles).to(torch.float32)
    got = got_t.numpy()
    in_range = np.abs(v.astype(np.int64)) <= 464
    bad_in = in_range & (got != ref)
    out_range = ~in_range
    nan_out = out_range & np.isnan(got)
    inf_out = out_range & np.isinf(got)
    fin_out = out_range & np.isfinite(got)
    gbits = _bf16_bits(got_t.to(torch.bfloat16))
    report = {
        "variant": variant,
        "recipe": "i2f_e4m3",
        "block_tiles": block_tiles,
        "n": int(len(v)),
        "in_range": int(in_range.sum()),
        "in_range_mismatch": int(bad_in.sum()),
        "out_of_range": int(out_range.sum()),
        "out_of_range_nan": int(nan_out.sum()),
        "out_of_range_inf": int(inf_out.sum()),
        "out_of_range_finite": int(fin_out.sum()),
        "out_of_range_holder_bits": sorted({f"{int(b):04x}" for b in gbits[out_range][:4096]})[:8],
        "examples": [
            f"{int(a)}->{float(g)} (torch {float(r)})"
            for a, g, r in zip(v[bad_in][:8], got[bad_in][:8], ref[bad_in][:8])
        ],
        "finite_out_examples": [f"{int(a)}->{float(g)}" for a, g in zip(v[fin_out][:8], got[fin_out][:8])],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"correctness_e4m3_{variant}_b{block_tiles}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    if variant in fuse_bench.EXACT_CLAIMED:
        assert report["in_range_mismatch"] == 0, report
        assert report["out_of_range_finite"] == 0, report
