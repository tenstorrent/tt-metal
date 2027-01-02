# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-PACK (CONTRACT.md §OP-PACK): llk::pack<pack_modifiers{.relu, .l1_acc, .sum_tiles}>(Dest src, L1 dst[, acc]).

LLK 1.0 usage reproduced: pack_tile / pack_block after a copy producer; pack_reconfig_data_format (absorbed: the
Dest -> L1 conversions below, incl. Int32 / UInt16 integer packs, D-03); pack_relu_config(ZERO_RELU) (.relu);
pack_reconfig_l1_acc (.l1_acc On, and Toggle::Runtime with accumulate = b > 0); l1_acc accumulation of a block's
tiles into one tile (.sum_tiles). Golden: the input as Dest holds it, converted to the output format; relu = max(x,
0); accumulation = a sequential sum rounded to the output format after every add (the packer adds into L1).
"""

from __future__ import annotations

import pytest
import torch
from llk2_common import (
    TILE_DATUMS,
    TILE_DIM,
    assert_matches,
    assert_negative_control,
    equivalence,
    golden_out,
    impl_params,
    lossless,
    make_operand,
    quantize,
)
from llk2_fpu_common import D, F, fmt_id, run_source, unpacks_to_dest

OP = "OP-PACK"
HEADERS = ("compute_api/pack.h", "compute_api/copy.h", "compute_api/dest.h")
IMPLS = impl_params("pack", *HEADERS)

# Dest format (from in + Dest mode) -> every L1 format the contract lists; integer packs (D-03).
PLAIN_FORMATS = [
    (F.Float16_b, F.Float16_b, D.No),
    (F.Float16_b, F.Bfp8_b, D.No),
    (F.Float16_b, F.Bfp4_b, D.No),
    (F.Float16_b, F.Float32, D.Yes),
    (F.Float32, F.Float32, D.Yes),
    (F.Float32, F.Float16_b, D.Yes),
    (F.Float32, F.Bfp8_b, D.Yes),
    (F.Int32, F.Int32, D.Yes),
    (F.UInt16, F.UInt16, D.No),
]
RELU_FORMATS = [PLAIN_FORMATS[0], PLAIN_FORMATS[1], PLAIN_FORMATS[4]]
ACC_FORMATS = [PLAIN_FORMATS[0], PLAIN_FORMATS[3], PLAIN_FORMATS[4]]
MODES = {"plain": 0, "relu": 1, "l1_acc_on": 2, "l1_acc_runtime": 3, "sum_tiles": 4}


def run_pack(impl, in_fmt, out_fmt, dest_acc, tiles, blocks, mode, seed=0):
    x = make_operand(
        TILE_DIM * blocks, tiles * TILE_DIM, in_fmt, seed=seed
    )  # block b = tile row b
    out_tiles = tiles if mode in (2, 3) else blocks if mode == 4 else tiles * blocks
    res = run_source(
        "llk2_pack_test.cpp",
        impl,
        in_fmt,
        out_fmt,
        dest_acc,
        {"TILES": tiles, "BLOCKS": blocks, "MODE": mode},
        x.device(),
        x.device(),
        x.tiles,
        x.tiles,
        out_tiles,
        unpack_to_dest=unpacks_to_dest(in_fmt, dest_acc),
    )
    return x, res


def _blocks(x, tiles, blocks):
    """[blocks, tiles, 1024] tile-ordered values of each block (block b = tile row b)."""
    return x.tiled.reshape(blocks, tiles, TILE_DATUMS)


def golden_accumulate(parts, out_fmt):
    """Sequential sum of parts (tile-ordered tensors), rounded to out_fmt after each add (L1 accumulation)."""
    acc = quantize(parts[0].clone(), out_fmt)
    for p in parts[1:]:
        acc = quantize(acc + quantize(p.clone(), out_fmt), out_fmt)
    return acc


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", PLAIN_FORMATS, ids=[fmt_id(*f) for f in PLAIN_FORMATS])
@pytest.mark.parametrize(
    "shape", [(1, 1), (4, 2)], ids=["tiles1xblocks1", "tiles4xblocks2"]
)
def test_llk2_pack_formats(impl, fmt, shape):
    in_fmt, out_fmt, dest_acc = fmt
    tiles, blocks = shape
    x, res = run_pack(impl, in_fmt, out_fmt, dest_acc, tiles, blocks, 0)
    golden = golden_out(x.rm, out_fmt)
    exact = lossless(in_fmt, out_fmt)
    # Lossy packs: PCC, plus <= 2 bf16 ULP where Dest holds bf16 (block rounding vs the harness quantizer). From a
    # Float32 Dest the packer rounds once while the golden quantizer goes through bf16 first: near-zero datums of a
    # block can differ by a full block step, so PCC only there (and for Bfp4_b).
    max_ulp = None if exact or out_fmt == F.Bfp4_b or in_fmt == F.Float32 else 2
    assert_matches(golden, res, out_fmt, exact=exact, max_ulp=max_ulp)
    equivalence(
        f"{OP}-{in_fmt.name}-{out_fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", RELU_FORMATS, ids=[fmt_id(*f) for f in RELU_FORMATS])
def test_llk2_pack_relu(impl, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    x, res = run_pack(impl, in_fmt, out_fmt, dest_acc, 2, 2, 1)
    golden = golden_out(x.rm.clamp(min=0.0), out_fmt)
    exact = lossless(in_fmt, out_fmt)
    assert_matches(golden, res, out_fmt, exact=exact, max_ulp=None if exact else 2)
    equivalence(
        f"{OP}-relu-{in_fmt.name}-{out_fmt.name}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("mode", ["l1_acc_on", "l1_acc_runtime"])
@pytest.mark.parametrize("fmt", ACC_FORMATS, ids=[fmt_id(*f) for f in ACC_FORMATS])
def test_llk2_pack_l1_acc(impl, mode, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    tiles, blocks = 2, 3
    x, res = run_pack(impl, in_fmt, out_fmt, dest_acc, tiles, blocks, MODES[mode])
    b = _blocks(x, tiles, blocks)
    golden = golden_accumulate([b[i].flatten() for i in range(blocks)], out_fmt)
    assert_matches(golden, res, out_fmt)
    equivalence(
        f"{OP}-{mode}-{in_fmt.name}-{out_fmt.name}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("fmt", ACC_FORMATS, ids=[fmt_id(*f) for f in ACC_FORMATS])
def test_llk2_pack_sum_tiles(impl, fmt):
    in_fmt, out_fmt, dest_acc = fmt
    tiles, blocks = 4, 2
    x, res = run_pack(impl, in_fmt, out_fmt, dest_acc, tiles, blocks, 4)
    b = _blocks(x, tiles, blocks)
    golden = torch.cat(
        [
            golden_accumulate([b[i, t] for t in range(tiles)], out_fmt)
            for i in range(blocks)
        ]
    )
    assert_matches(golden, res, out_fmt)
    equivalence(
        f"{OP}-sum_tiles-{in_fmt.name}-{out_fmt.name}",
        impl,
        res,
        out_fmt,
        bitwise_expected=True,
    )


# ---- negative controls ----------------------------------------------------------------------------------------


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_pack_negctl_relu_missing(impl):
    """A relu pack compared against the plain golden must fail (detects relu not applied)."""
    x, res = run_pack(impl, F.Float16_b, F.Float16_b, D.No, 1, 1, 1)
    assert_negative_control(golden_out(x.rm, F.Float16_b), res, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_pack_negctl_l1_acc_overwrite(impl):
    """An l1_acc pack compared against the last block alone (overwrite, no accumulation) must fail."""
    tiles, blocks = 2, 3
    x, res = run_pack(impl, F.Float16_b, F.Float16_b, D.No, tiles, blocks, 3)
    wrong = quantize(_blocks(x, tiles, blocks)[-1].flatten().clone(), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_pack_negctl_sum_tiles_first_only(impl):
    """A sum_tiles pack compared against its first tile alone must fail."""
    tiles, blocks = 4, 1
    x, res = run_pack(impl, F.Float16_b, F.Float16_b, D.No, tiles, blocks, 4)
    wrong = quantize(_blocks(x, tiles, blocks)[0, 0].clone(), F.Float16_b)
    assert_negative_control(wrong, res, F.Float16_b)
