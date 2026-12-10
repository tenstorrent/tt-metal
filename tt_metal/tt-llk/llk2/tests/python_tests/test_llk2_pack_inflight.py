# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""LLK 2.0 pack: a configuration change issued while the pack before it is still running.

pack_configure (llk_lib/pack.h) starts with its one wait for the packer, and execute relies on it: no format, ReLU,
MOP, address counter, Dest offset or L1 address write may reach the packer before the earlier pack's PACRs are done.
The kernel (llk2_pack_inflight_compute_api_test.cpp) packs one Dest tensor of TILES Float32 tiles (the longest pack a
32-bit Dest gives) SLOTS times per round, each pack configured differently from the one before:
  formats  Float32, Float16_b, Float32, Float16_b
  relu     off, on, off, on
  tiles    all tiles, the last tile, all tiles, the first tile (the cache path that reprograms only the MOP)
Every slot is compared byte for byte with the same pack issued alone (ONLY = s: one pack a round, behind the Dest
hand-off), so whatever the earlier pack's tail picks up from the later configuration shows. The opt.codesize
verifier's mutant MR1 (configure without the wait) is the case this guards.

Silicon only: ttsim executes a PACR when it issues, so a later config write can never overtake it and every case
passes there with or without the wait. On Blackhole silicon MR1 fails the relu case every time: in the first pack's
last face (datums 3912..4093 of 4096) the 80 negative datums come out as 0, the next pack's ReLU. The formats and
tiles cases did not show it there.
"""

from dataclasses import dataclass

import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.param_config import parametrize
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import BuildMode, TestConfig
from helpers.test_variant_parameters import DEST_SYNC, TemplateParameter
from llk2_common import DEST_HALF_TILES, TILE_DATUMS, unwrap_case
from llk2_paths import cpp_source, include_dirs

ROUNDS = 2
SLOTS = 4
TILES = DEST_HALF_TILES[DestAccumulation.Yes]  # a full Dest section of 32-bit tiles: the longest pack
ALL = 0xFFFFFFFF
SEQUENCES = {"formats": 0, "relu": 1, "tiles": 2}
TILE_BYTES = TILE_DATUMS * 4  # a Float32 slot tile


@dataclass
class LLK2_PACK_INFLIGHT(TemplateParameter):
    seq: int
    only: int

    def convert_to_cpp(self) -> str:
        return (
            f"constexpr std::uint32_t SEQ = {self.seq};\n"
            f"constexpr std::uint32_t ROUNDS = {ROUNDS};\n"
            f"constexpr std::uint32_t SLOTS = {SLOTS};\n"
            f"constexpr std::uint32_t TILES = {TILES};\n"
            f"constexpr std::uint32_t ONLY = {self.only:#x};"
        )


def launch(seq, x, only):
    """The launch that issues pack ONLY = only of every round (ALL: every pack)."""
    return TestConfig(
        cpp_source("llk2_pack_inflight_compute_api_test.cpp"),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        templates=[DEST_SYNC(), LLK2_PACK_INFLIGHT(SEQUENCES[seq], only)],
        runtimes=[],
        variant_stimuli=StimuliConfig(
            x,
            DataFormat.Float32,
            x,
            DataFormat.Float32,
            DataFormat.Float32,
            tile_count_A=TILES,
            tile_count_B=TILES,
            tile_count_res=ROUNDS * SLOTS * TILES,
        ),
        dest_acc=DestAccumulation.Yes,
        unpack_to_dest=True,  # Float32 copied to the 32-bit Dest exactly
        compile_time_formats=True,
        include_dirs=include_dirs(),
    )


def run_slots(configuration):
    """The output bytes of one launch, as [ROUNDS][SLOTS] slots of TILES Float32 tiles. The result buffer is cleared
    first, so a slot the launch does not write cannot keep an earlier launch's bytes."""
    if TestConfig.BUILD_MODE != BuildMode.PRODUCE:
        configuration.variant_stimuli.clear_result_buffer(TestConfig.TENSIX_LOCATION)
    configuration.run()
    raw = configuration.variant_stimuli.collect_raw_result_bytes(
        TestConfig.TENSIX_LOCATION
    )
    slot_bytes = TILES * TILE_BYTES
    assert len(raw) == ROUNDS * SLOTS * slot_bytes, "Result buffer does not hold every slot"
    return [
        [
            raw[(SLOTS * r + s) * slot_bytes : (SLOTS * r + s + 1) * slot_bytes]
            for s in range(SLOTS)
        ]
        for r in range(ROUNDS)
    ]


def written_bytes(seq, s):
    """How many bytes of slot s its pack writes: only those are compared (the rest holds whatever L1 held)."""
    if seq == "formats" and s % 2 == 1:
        return TILES * TILE_DATUMS * 2
    if seq == "tiles" and s % 2 == 1:
        return TILE_BYTES
    return TILES * TILE_BYTES


@parametrize(seq=list(SEQUENCES))
def test_llk2_pack_inflight(seq):
    seq = unwrap_case(seq)
    n = TILES * TILE_DATUMS
    generator = torch.Generator().manual_seed(17 + SEQUENCES[seq])
    # Every datum different, both signs, full Float32 mantissas: a datum read from the wrong Dest row, rounded to
    # Float16_b, clamped by ReLU or written to the wrong address differs in its bytes.
    x = (torch.randn(n, generator=generator) * 8).to(torch.float32)
    assert (x < 0).sum() > n // 8

    launches = {only: launch(seq, x, only) for only in (ALL, *range(SLOTS))}
    for configuration in launches.values():
        configuration.prepare()  # every ELF built before the first run (a compile-only session stops at the first)

    together = run_slots(launches[ALL])
    bad = []
    for s in range(SLOTS):
        alone = run_slots(launches[s])
        for r in range(ROUNDS):
            w = written_bytes(seq, s)
            if together[r][s][:w] != alone[r][s][:w]:
                differ = sum(a != b for a, b in zip(together[r][s][:w], alone[r][s][:w]))
                bad.append((r, s, differ))
            # The alone launch wrote its slot (not the cleared buffer's 0xA5 sentinel).
            assert alone[r][s][:w] != bytes([0xA5]) * w, f"round {r} slot {s}: the pack alone wrote nothing"
    assert not bad, (
        f"{seq}: slots that differ from the same pack issued alone (round, slot, bytes): {bad}"
    )

    # The plain Float32 pack is x (to the copy's precision), and the other configuration writes something else in its
    # bytes, so the comparison above can see one configuration's output where the other's belongs.
    for r in range(ROUNDS):
        plain = torch.frombuffer(bytearray(together[r][0]), dtype=torch.float32)
        assert torch.allclose(plain, x, rtol=2.0**-7, atol=0), f"round {r}: the plain pack is not x"
        assert together[r][2] == together[r][0], f"round {r}: the two plain packs differ"
        w = written_bytes(seq, 1)
        if seq == "tiles":
            assert together[r][1][:w] == together[r][0][-w:], f"round {r}: the last-tile pack is not y's last tile"
            assert together[r][3][:w] == together[r][0][:w], f"round {r}: the first-tile pack is not y's first tile"
        else:
            assert together[r][1][:w] != together[r][0][:w], f"round {r}: {seq} changes nothing in the bytes"
