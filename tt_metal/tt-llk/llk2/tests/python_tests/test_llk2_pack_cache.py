# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 pack: back-to-back packs of one Dest tensor that differ in one field of their Plan.

llk-lib's pack skips its configure when the packer is still programmed for the same pack parameters
(llk_lib/pack.h, pack_configure_once). The kernel (llk2_pack_cache_compute_api_test.cpp, based on the opt.pack
verifier's adversarial kernel) packs one copied Dest tensor several times per round, each pack differing from the one
before in one field, so a configuration reused when it must not be shows up as one slot holding another's values:
  formats  UInt8 <-> Int8 (one format_id, configured differently): OUT, OTHER, OUT, OTHER slots, compared as bytes
  relu     on, off, on, on: the on slots are max(off slot, 0), the off slot keeps its negatives
  l1_acc   off, off then on, off again: slot 0 is twice slot 1, and slot 1 is y (a stale On would add)
  repeat   the same Plan four times: a hit skips configure, the address counter reset included, so every slot must
           be byte-identical to the first (block form: Float16_b, Float32; per-tile form: Bfp8_b)
  gpr      as repeat, after the pack thread set the high half of execute's Dest row GPR (configure must clear it)
  tilecount  one configuration at alternating tile counts (one tile of y first, then y): slots 1 and 3 are y, slot 0's
           first tile is y's tile 1, slot 2's first tile is y's tile 0, byte for byte, every round
  tiny     as repeat with tiny (1x32) L1 tiles: row 0 of each of the 2 Dest tiles, four times (opt.pack_launch verifier
           gap G1: a tiny execute that leaves channel 0's Z moved, mutant MA2)
  tiles    1 tile, 2 tiles, 1 tile, 2 tiles of the same Dest tensor: Plans that differ only in the tile count
           (opt.pack_launch verifier gap G3: a configure tag without the tile count, mutant MT1)
ROUNDS rounds alternate the Dest ring's sections; every pack after the kernel's first follows another pack.
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, format_dict
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import DEST_SYNC, TemplateParameter
from llk2_common import TILE_DATUMS, unwrap_case
from llk2_paths import cpp_source, include_dirs

ROUNDS = 4
SLOTS = 4
TILES = 2  # the Dest tensor and every slot: one tile row of two tiles
SEQUENCES = {"formats": 0, "relu": 1, "l1_acc": 2, "repeat": 3, "gpr": 4, "tilecount": 5, "tiny": 6, "tiles": 7}


@dataclass
class LLK2_PACK_CACHE(TemplateParameter):
    seq: int

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t SEQ = {self.seq};\n"
            f"constexpr std::uint32_t ROUNDS = {ROUNDS};\n"
            f"constexpr std::uint32_t SLOTS = {SLOTS};"
        )


CASES = [
    ("formats", DataFormat.UInt8),
    ("formats", DataFormat.Int8),
    ("relu", DataFormat.Float32),
    ("relu", DataFormat.Float16_b),
    ("l1_acc", DataFormat.Float32),
    ("l1_acc", DataFormat.Float16_b),
    ("repeat", DataFormat.Float16_b),
    ("repeat", DataFormat.Float32),
    ("repeat", DataFormat.Bfp8_b),
    ("gpr", DataFormat.Float16_b),
    ("gpr", DataFormat.Bfp8_b),
    ("tilecount", DataFormat.Float16_b),
    ("tilecount", DataFormat.Float32),
    ("tilecount", DataFormat.Bfp8_b),
    ("tiny", DataFormat.Float16_b),
    ("tiny", DataFormat.Float32),
    ("tiles", DataFormat.Float16_b),
    ("tiles", DataFormat.Float32),
    ("tiles", DataFormat.Bfp8_b),
]


@parametrize(case=CASES)
def test_llk2_pack_cache(case):
    seq, out_format = unwrap_case(case)
    n = TILES * TILE_DATUMS
    generator = torch.Generator().manual_seed(SEQUENCES[seq])
    if seq == "formats":
        # Exact integers, both signs: the two 8-bit formats must store the negatives differently.
        x = torch.randint(-100, 101, (n,), generator=generator).to(torch.float32)
    else:
        x = (torch.randn(n, generator=generator) * 8).to(torch.float32)
    assert (x < 0).sum() > n // 8

    configuration = TestConfig(
        cpp_source("llk2_pack_cache_compute_api_test.cpp"),
        InputOutputFormat(DataFormat.Float32, out_format),
        templates=[DEST_SYNC(), LLK2_PACK_CACHE(SEQUENCES[seq])],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            x,
            DataFormat.Float32,
            x,
            DataFormat.Float32,
            out_format,
            tile_count_A=TILES,
            tile_count_B=TILES,
            tile_count_res=ROUNDS * SLOTS * TILES,
        ),
        dest_acc=DestAccumulation.Yes,
        unpack_to_dest=True,  # Float32 copied to the 32-bit Dest exactly
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )
    res = torch.tensor(configuration.run().result, dtype=format_dict[out_format])
    assert len(res) == ROUNDS * SLOTS * n, "Result tensor does not hold every slot"
    slots = res.view(ROUNDS, SLOTS, n)

    if seq == "formats":
        raw = slots.view(torch.uint8) if out_format == DataFormat.Int8 else slots
        first = raw[0][0]
        other = raw[0][1]
        bad = [
            (r, s)
            for r in range(ROUNDS)
            for s in range(SLOTS)
            if not torch.equal(raw[r][s], first if s % 2 == 0 else other)
        ]
        assert not bad, f"slots that differ from the first pack of their format (round, slot): {bad}"
        assert not torch.equal(first, other), "UInt8 and Int8 packs of negatives must not be the same bytes"
        return

    if seq == "tilecount":
        half = n // TILES
        full = slots[0][1]
        tile0, tile1 = full[:half], full[half:]
        tolerance = 2.0**-6 if out_format == DataFormat.Bfp8_b else 2.0**-7
        assert torch.allclose(full.float(), x, rtol=tolerance, atol=tolerance * x.abs().max().item()), "the first 2-tile pack is not x"
        bad = []
        for r in range(ROUNDS):
            for s in (1, 3):
                if not torch.equal(slots[r][s], full): bad.append((r, s))
            if not torch.equal(slots[r][0][:half], tile1): bad.append((r, 0))
            if not torch.equal(slots[r][2][:half], tile0): bad.append((r, 2))
        assert not bad, f"slots that differ (round, slot): {bad}"
        return

    if seq == "tiny":
        # A 1x32 L1 tile is face 0's row 0 then face 1's row 0 of its Dest tile: tile t's datums t*1024 + [0:16] and
        # t*1024 + 256 + [0:16]. Only the first TILES * 32 datums of a slot are written.
        rows = torch.cat([torch.cat([x[t * TILE_DATUMS : t * TILE_DATUMS + 16], x[t * TILE_DATUMS + 256 : t * TILE_DATUMS + 272]]) for t in range(TILES)])
        heads = slots[:, :, : TILES * 32]
        first = heads[0][0]
        bad = [(r, s) for r in range(ROUNDS) for s in range(SLOTS) if not torch.equal(heads[r][s], first)]
        assert not bad, f"tiny slots that differ from the first tiny pack of the same Plan (round, slot): {bad}"
        tolerance = 2.0**-7
        assert torch.allclose(first.float(), rows, rtol=tolerance, atol=tolerance * rows.abs().max().item()), "the first tiny pack is not row 0 of each tile"
        return

    if seq == "tiles":
        # slots 1, 3: both tiles; slots 0, 2: tile 0 alone (only its first TILE_DATUMS datums are written)
        first = slots[0][1]
        bad = [
            (r, s)
            for r in range(ROUNDS)
            for s in range(SLOTS)
            if not torch.equal(slots[r][s] if s % 2 == 1 else slots[r][s][:TILE_DATUMS], first if s % 2 == 1 else first[:TILE_DATUMS])
        ]
        assert not bad, f"slots that differ from the first pack of their tile count (round, slot): {bad}"
        tolerance = 2.0**-6 if out_format == DataFormat.Bfp8_b else 2.0**-7
        assert torch.allclose(first.float(), x, rtol=tolerance, atol=tolerance * x.abs().max().item()), "the first pack is not x"
        return

    if seq in ("repeat", "gpr"):
        first = slots[0][0]
        bad = [(r, s) for r in range(ROUNDS) for s in range(SLOTS) if not torch.equal(slots[r][s], first)]
        assert not bad, f"slots that differ from the round's first pack of the same Plan (round, slot): {bad}"
        tolerance = 2.0**-6 if out_format == DataFormat.Bfp8_b else 2.0**-7
        assert torch.allclose(first.float(), x, rtol=tolerance, atol=tolerance * x.abs().max().item()), "the first pack is not x"
        return

    for r in range(ROUNDS):
        y = slots[r][1]
        assert torch.allclose(y.float(), x, rtol=2.0**-7, atol=0), f"round {r}: the plain pack is not x"
        if seq == "relu":
            assert (y < 0).any(), f"round {r}: the pack without ReLU lost its negatives"
            clamped = torch.clamp(y, min=0)
            for s in (0, 2, 3):
                assert torch.equal(slots[r][s], clamped), f"round {r} slot {s}: not the ReLU of the plain pack"
        else:
            assert torch.equal(slots[r][0], y * 2), f"round {r}: off then on is not twice the plain pack"
