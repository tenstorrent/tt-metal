# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the experimental Dest tile chain: Dest handed from thread to thread a tile at a time.

Exercises experimental/llk_dest_tile_chain.h (the three semaphores' init, post, take and get) through the three
threads' sides of it: experimental/llk_math_dest_tiles.h (the math thread takes a Dest section whose tiles have their
start values and hands its tiles to the pack thread), experimental/llk_pack_dest_tiles.h (the pack thread packs a tile
once it is handed over and hands it on when its pack has ended, the last one by a pack of one row into a scratch row
through the packer's second buffer descriptor, BFD_ID_PACK0_ALT) and experimental/llk_sfpu_bcast_rows.h (the fourth
thread copies a row of an L1 buffer down every row of a tile that the packer has read, from unpacker 2 through SrcS
and the SFPU, and says when a section's tiles have their start values).

The kernel runs passes over accumulators in Dest, as the Quasar conv2d codegen kernels do. A pass's accumulators are
some Dest tiles of one Dest section (a half of the 16-bit Dest), the two sections in turn. A pass sums KT products
into each of them, one product at a time (experimental/llk_math_matmul_reuse.h, with the Dest address running over
the whole of Dest: the Dest section base stays where the chain's init leaves it), and the pack thread packs them. The
first pass starts without the chain, as the kernels' does, on a section that is free and cleared. Every later pass
takes its section from the fourth thread, which has copied a start row into each tile once the packer had read what
the section's pass before left there. A pass's first tiles are handed to the packer with a unit each, behind the
product after a tile's last one, and the others, at least its last two, with one unit for all of them behind the
pass's last product (the product after the first one's last, so that unit too follows a written result).

The values are small integers, so every sum is exact in Float16_b and the output is compared bit for bit. Input 0's
tiles have a single one in each row (a product copies rows of input 1), input 1's hold two bits a K step (0 to 3,
times 4 in the second K step) and the start rows the four bits above them (16 to 240). The golden of an output tile
is its start row in every row, zero in the first pass, plus its products: a tile that was packed before its last
product, started from another row or half row, missed a product or a start value, or was packed from another Dest
tile differs from it.

Buffer C holds the start rows and, in its last tile, what the test reads back beside the output:
  - the scratch row, which must hold the first row of Dest as the operation's last hand-on found it, with the datums
    around it untouched;
  - the units of the three semaphores, which the fourth thread reads once every thread has run its last instruction
    of the chain (the math and the pack thread each end with a unit that it takes first): all zero. It then posts a
    unit and reads one, and takes it and reads zero, which shows that the counts read are the semaphores'. Last it
    posts a unit into each semaphore, calls the chain's init on it and reads zero: the threads' own inits find their
    semaphores at zero, so the run itself shows nothing of what they set.

Each thread first leaves its Dest addressing as another operation can: the math thread and the packer on the second
half of Dest, which the chain's inits undo. The fourth thread's init leaves its Dest section base alone, so the kernel
sets it to the register's start, where the conv2d kernels find it.

The cases (CHAIN_CASES) are passes of the kernels' shapes (two accumulators a tile-row, those of the last two
tile-rows handed over with one unit) over one to seven passes, with both sections full, and with passes that shrink
and grow (units taken for tiles that get no start value, and tiles written with no unit to take). The others take
each function's parameters to their edges: a unit for every tile but the last and a unit a pass, odd tile counts, a
section's tiles from another tile than its first up to Dest's last tile, a pass's last tile handed on by the next
pass's first pack instead of the scratch row's (with a unit a pass the math thread then reaches its wait for a
section before the section's last start value is written, and its hand-over has to come ahead of that wait), rows
kept over several passes, either row of a load first, rows whose halves lie 16 rows apart and in adjacent rows, the
buffer's first and last rows, and one K step.

Not covered: a 32-bit Dest and other tile shapes (the chain's row broadcast and pack are for a 16-bit Dest and 32x32
tiles), the semaphores' maxima (a smaller one only makes a post wait), a start of the operation with units left in a
semaphore (the chain requires them at zero), and what the functional simulator does not model: that a tile's unit
follows the end of the write of its last result and the end of its pack.

Functional only: the chain is the hand-over of the Quasar conv2d codegen kernels, whose performance is measured at the
op level.
"""

import zlib
from dataclasses import dataclass, replace

import pytest
import torch
from helpers.device import BootMode
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, format_dict
from helpers.param_config import input_output_formats, parametrize, runtime
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import MATH_FIDELITY, RuntimeParameter
from helpers.tilize_untilize import tilize_block

TILE_DIM = 32
TILE_DATUMS = TILE_DIM * TILE_DIM
ROW_DATUMS = 16  # a row of buffer C: the unit of the fourth thread's loads and of the scratch row
FACE_ROWS = 16
TILE_ROWS = TILE_DATUMS // ROW_DATUMS  # rows of 16 datums in a tile: its four faces'
SECTION_TILES = 8  # a Dest section of the chain: a half of the 16-bit Dest
MAX_PASSES = 8
KT_MAX = 2
IN0_POOL = 5  # input 0's tiles; product n takes tile n % IN0_POOL
IN1_POOL = 7  # input 1's tiles of one K step; product n takes tile n % IN1_POOL of its K step's
ROW_TILES = 6  # buffer C's tiles of start rows; the report tile lies behind them
ROWS = ROW_TILES * TILE_ROWS
SCRATCH_ROW = 37  # the row of the report tile that the pack thread's own hand-on writes
REPORT_ROW = 41  # the row of the report tile with the semaphores' units
SENTINEL = -1.0  # the report tile where the kernel writes nothing: no sum is negative
MAX_TILES_NAMED = 12  # of the output tiles that differ, in a failure's message

# The report's datums, each 1 + units / 128: the units left in each semaphore, then HALF_READY's behind a post and
# behind that unit's take, then each semaphore's behind a post and the chain's init (the kernel posts a unit only
# into a semaphore that it reads as zero).
REPORT = (
    ("ACC_DONE at the end", 0),
    ("TILE_FREE at the end", 0),
    ("HALF_READY at the end", 0),
    ("HALF_READY behind a post", 1),
    ("HALF_READY behind its take", 0),
    ("ACC_DONE behind a post and the init", 0),
    ("TILE_FREE behind a post and the init", 0),
    ("HALF_READY behind a post and the init", 0),
)

# The fields of a pass's word from bit 0 up, with their widths (chain_pass in the kernel source reads them).
PASS_FIELDS = (
    ("tiles", 4),
    ("own", 3),
    ("done", 1),
    ("lead", 1),
    ("half", 5),
    ("row0", 9),
    ("row1", 9),
)


@dataclass(frozen=True)
class Load:
    """The two rows the fourth thread loads: row r's left half is L1 row `row<r>` of buffer C (a row of 16 datums),
    its right half lies `half` rows behind it."""

    row0: int
    row1: int
    half: int

    def halves(self, row):
        left = self.row1 if row else self.row0
        return left, left + self.half


def tile_first_rows(tile0, tile1):
    """The first rows of two tiles of buffer C: a row's halves are the first rows of the tile's two top faces."""
    return Load(tile0 * TILE_ROWS, tile1 * TILE_ROWS, FACE_ROWS)


def packed_rows(row0, row1):
    """Two rows that lie packed in buffer C: a row's halves are adjacent L1 rows."""
    return Load(row0, row1, 1)


# The loads that a case's chained passes take in turn, unless a pass names its own: the buffer's first row and its
# last tile, its last two rows, rows above 255, and a row whose left half is the other row's right half.
LOADS = (
    tile_first_rows(0, ROW_TILES - 1),
    packed_rows(ROWS - 2, 97),
    tile_first_rows(4, 2),
    packed_rows(210, 211),
)


@dataclass(frozen=True)
class Pass:
    """One pass.

    tiles: its accumulators, Dest tiles of one section from the case's first tile on.
    own: the first `own` of them are handed to the packer with a unit each, the others (two at least) with one unit
        for all.
    done: the pack thread hands the pass's last tile on itself, by a pack of the scratch row; False: the next pass's
        first pack hands it on.
    lead: the row of the load that the pass's first tile starts from; the tiles take lead, other, other, lead, ...
    load: the rows loaded ahead of the pass; None: the next of LOADS, or with `keep` the rows of the load before.
    """

    tiles: int
    own: int = 0
    done: bool = True
    lead: int = 0
    load: Load = None
    keep: bool = False

    def word(self):
        """The pass as the kernel reads it (PASS_FIELDS)."""
        load = self.load or Load(0, 0, 0)
        values = dict(
            tiles=self.tiles,
            own=self.own,
            done=int(self.done),
            lead=self.lead,
            half=load.half,
            row0=load.row0,
            row1=load.row1,
        )
        word = shift = 0
        for name, bits in PASS_FIELDS:
            assert 0 <= values[name] < 1 << bits, f"{name} does not fit its field"
            word |= values[name] << shift
            shift += bits
        return word


def kernel_pass(tile_rows, **attributes):
    """A pass of the conv2d kernels' shape: two accumulators a tile-row, those of the last two tile-rows handed over
    with one unit and each one before them with its own."""
    tiles = 2 * tile_rows
    return Pass(tiles, own=max(tiles - 4, 0), **attributes)


@dataclass(frozen=True)
class ChainCase:
    """A run of passes. `first_tile`: the tile of its section that a pass's first accumulator is."""

    name: str
    passes: tuple
    kt: int = KT_MAX
    first_tile: int = 0

    def __str__(self):
        return self.name


def chain_case(name, passes, kt=KT_MAX, first_tile=0):
    """The case, with every chained pass's load filled in and checked against what the kernel can run."""
    assert 1 <= len(passes) <= MAX_PASSES and 1 <= kt <= KT_MAX
    filled = []
    for p, chain_pass in enumerate(passes):
        assert 2 <= chain_pass.tiles <= SECTION_TILES - first_tile
        # (the one unit of a pass's last tiles follows its last product, which must not be the first one's last)
        assert 0 <= chain_pass.own <= chain_pass.tiles - 2
        if p == 0 or chain_pass.keep:
            # (the first pass has no start row, and the first chained pass has no load before it to keep)
            assert chain_pass.load is None and not (p == 1 and chain_pass.keep)
        elif chain_pass.load is None:
            chain_pass = replace(chain_pass, load=LOADS[(p - 1) % len(LOADS)])
        filled.append(chain_pass)
    assert filled[-1].done, "the operation's last tile is handed on by the pack thread"
    return ChainCase(name, tuple(filled), kt, first_tile)


@dataclass
class CHAIN_PASSES(RuntimeParameter):
    """A case as the kernel reads it: its counts, where the parts of the buffers lie, and a word a pass."""

    passes: int
    kt: int
    first_tile: int
    in0_pool: int
    in1_pool: int
    row_tiles: int
    scratch_row: int
    report_row: int
    shape_0: int = 0
    shape_1: int = 0
    shape_2: int = 0
    shape_3: int = 0
    shape_4: int = 0
    shape_5: int = 0
    shape_6: int = 0
    shape_7: int = 0

    @staticmethod
    def of(case):
        return CHAIN_PASSES(
            len(case.passes),
            case.kt,
            case.first_tile,
            IN0_POOL,
            IN1_POOL,
            ROW_TILES,
            SCRATCH_ROW,
            REPORT_ROW,
            *(chain_pass.word() for chain_pass in case.passes),
        )

    def convert_to_cpp(self) -> str:
        shapes = ", ".join(str(getattr(self, f"shape_{p}")) for p in range(MAX_PASSES))
        return "\n".join(
            [
                f"constexpr std::uint32_t CHAIN_PASSES = {self.passes};",
                f"constexpr std::uint32_t KT_DIM = {self.kt};",
                f"constexpr std::uint32_t FIRST_TILE = {self.first_tile};",
                f"constexpr std::uint32_t IN0_POOL = {self.in0_pool};",
                f"constexpr std::uint32_t IN1_POOL = {self.in1_pool};",
                f"constexpr std::uint32_t ROW_TILES = {self.row_tiles};",
                f"constexpr std::uint32_t SCRATCH_ROW = {self.scratch_row};",
                f"constexpr std::uint32_t REPORT_ROW = {self.report_row};",
                f"constexpr std::uint32_t PASS_SHAPE[{MAX_PASSES}] = {{{shapes}}};",
            ]
        )

    def convert_to_struct_fields(self) -> tuple[str, str]:
        return (
            "std::uint32_t CHAIN_PASSES;\n"
            "std::uint32_t KT_DIM;\n"
            "std::uint32_t FIRST_TILE;\n"
            "std::uint32_t IN0_POOL;\n"
            "std::uint32_t IN1_POOL;\n"
            "std::uint32_t ROW_TILES;\n"
            "std::uint32_t SCRATCH_ROW;\n"
            "std::uint32_t REPORT_ROW;\n"
            f"std::uint32_t PASS_SHAPE[{MAX_PASSES}];",
            f"IIIIIIII{MAX_PASSES}I",
        )


def _stimuli(case):
    """Input 0's tiles [IN0_POOL, 32, 32], input 1's [KT_MAX * IN1_POOL, 32, 32] (K step k's from tile k * IN1_POOL
    on) and buffer C's rows [ROWS, 16]: the integers of the module docstring, as float64.

    Every case has values of its own: what the case before left in the output buffer then matches no golden of this
    one, so a tile that is not packed shows.
    """
    generator = torch.Generator().manual_seed(zlib.crc32(case.name.encode()))
    columns = torch.randint(0, TILE_DIM, (IN0_POOL, TILE_DIM), generator=generator)
    in0 = torch.nn.functional.one_hot(columns, TILE_DIM).to(torch.float64)
    digits = torch.randint(
        0, 4, (KT_MAX, IN1_POOL, TILE_DIM, TILE_DIM), generator=generator
    )
    in1 = (digits * 4 ** torch.arange(KT_MAX)[:, None, None, None]).to(torch.float64)
    start_digits = torch.randint(1, 16, (ROWS, ROW_DATUMS), generator=generator)
    return (
        in0,
        in1.reshape(KT_MAX * IN1_POOL, TILE_DIM, TILE_DIM),
        (16 * start_digits).to(torch.float64),
    )


def _golden(case, in0, in1, c_rows):
    """The output tiles [tiles, 32, 32] in the order of L1, the (pass, Dest tile of the pass) of each, and the first
    row of Dest at the kernel's end.

    As the kernel runs: product n takes tile n % IN0_POOL of input 0 and tile n % IN1_POOL of its K step's input 1
    tiles; tile q of a chained pass starts from row (q ^ (q >> 1) ^ lead) & 1 of the last load; a pass's tiles go to
    L1 in the reverse of their Dest order.
    """
    outputs = []
    names = []
    dest = {}
    product = 0
    loaded = None
    for p, chain_pass in enumerate(case.passes):
        if p != 0 and chain_pass.load is not None:
            loaded = chain_pass.load
        sums = torch.zeros(chain_pass.tiles, TILE_DIM, TILE_DIM, dtype=torch.float64)
        for k in range(case.kt):
            for q in range(chain_pass.tiles):
                in1_tile = k * IN1_POOL + product % IN1_POOL
                sums[q] += in0[product % IN0_POOL] @ in1[in1_tile]
                product += 1
        for q in range(chain_pass.tiles):
            if p != 0:
                left, right = loaded.halves((q ^ (q >> 1) ^ chain_pass.lead) & 1)
                sums[q] += torch.cat([c_rows[left], c_rows[right]])
            dest[(p % 2) * SECTION_TILES + case.first_tile + q] = sums[q]
        for q in reversed(range(chain_pass.tiles)):
            outputs.append(sums[q])
            names.append(f"pass {p} tile {q}")
    # (a Dest tile that no pass used is as the launch cleared it)
    first_dest_row = dest.get(0, torch.zeros(TILE_DIM, TILE_DIM))[0, :ROW_DATUMS]
    return torch.stack(outputs), names, first_dest_row


def _tilized(tiles, data_format):
    """[tiles, 1024]: each [32, 32] tile in its L1 layout."""
    return torch.stack(
        [
            tilize_block(tile, [TILE_DIM, TILE_DIM], data_format).flatten()
            for tile in tiles
        ]
    )


def _report_problems(report, first_dest_row):
    """What is wrong in the report tile [TILE_ROWS, 16] that the kernel left behind buffer C's rows."""
    problems = []
    units = [
        None if datum == SENTINEL else (datum - 1) * 128
        for datum in report[REPORT_ROW, : len(REPORT)].tolist()
    ]
    if units != [expected for _, expected in REPORT]:
        read = ", ".join(
            f"{name}: {'not read' if value is None else format(value, 'g')} (expected {expected})"
            for (name, expected), value in zip(REPORT, units)
        )
        problems.append(f"semaphore units read back: {read}")
    if not torch.equal(report[SCRATCH_ROW], first_dest_row):
        problems.append(
            f"the scratch row holds {report[SCRATCH_ROW].tolist()}, "
            f"the first row of Dest is {first_dest_row.tolist()}"
        )
    written = report != SENTINEL
    written[SCRATCH_ROW] = False
    written[REPORT_ROW, : len(REPORT)] = False
    if written.any():
        rows = sorted(set(torch.nonzero(written)[:, 0].tolist()))
        problems.append(f"rows {rows} of the report tile were written")
    return problems


def _run_dest_tile_chain(formats, case, boot_mode):
    torch_format = format_dict[formats.input_format]
    in0, in1, c_rows = _stimuli(case)
    golden, names, first_dest_row = _golden(case, in0, in1, c_rows)
    assert golden.max() < 256, "a sum needs more than Float16_b's eight bits"
    tile_count_res = golden.shape[0]

    # Buffer C: the rows, row after row, and the report tile.
    report_tile = torch.full((TILE_ROWS, ROW_DATUMS), SENTINEL, dtype=torch.float64)
    buffer_C = torch.cat([c_rows, report_tile]).flatten().to(torch_format)

    stimuli = StimuliConfig(
        # Input 0 stays row-major, its tiles one under the other: the unpacker tilizes it. Input 1 is tiled.
        in0.flatten().to(torch_format),
        formats.input_format,
        _tilized(in1, formats.input_format).flatten(),
        formats.input_format,
        formats.output_format,
        tile_count_A=IN0_POOL,
        tile_count_B=KT_MAX * IN1_POOL,
        tile_count_res=tile_count_res,
        buffer_C=buffer_C,
        stimuli_C_format=formats.input_format,
        tile_count_C=ROW_TILES + 1,
        num_faces=4,
    )
    configuration = TestConfig(
        test_name="sources/quasar/dest_tile_chain_quasar_test.cpp",
        formats=formats,
        templates=[MATH_FIDELITY(MathFidelity.LoFi)],
        runtimes=[CHAIN_PASSES.of(case)],
        variant_stimuli=stimuli,
        unpack_to_dest=False,
        boot_mode=boot_mode,
    )
    outcome = configuration.run()

    result = torch.tensor(outcome.result, dtype=torch_format)
    assert result.numel() == golden.numel(), "result size"
    result = result.view(tile_count_res, TILE_DATUMS)
    c_after = torch.tensor(
        stimuli.collect_buffer_c_results(TestConfig.TENSIX_LOCATION), dtype=torch_format
    ).view(ROW_TILES + 1, TILE_ROWS, ROW_DATUMS)

    problems = []
    # Bit for bit: the 16-bit patterns, tile by tile.
    same = (
        result.view(torch.int16)
        == _tilized(golden, formats.output_format).view(torch.int16)
    ).all(dim=1)
    if not same.all():
        wrong = [names[tile] for tile in torch.nonzero(~same).flatten().tolist()]
        listed = ", ".join(wrong[:MAX_TILES_NAMED]) + (
            ", ..." if len(wrong) > MAX_TILES_NAMED else ""
        )
        problems.append(
            f"{len(wrong)} of {tile_count_res} output tiles differ from the golden: {listed}"
        )
    problems += _report_problems(c_after[ROW_TILES].to(torch.float64), first_dest_row)
    if not torch.equal(c_after[:ROW_TILES], buffer_C.view_as(c_after)[:ROW_TILES]):
        problems.append("buffer C's rows were written")
    assert not problems, "; ".join(problems)


CHAIN_CASES = [
    # From one pass up, in the kernels' shape of four tile-rows: no chained pass; one, whose section is written with
    # no tile to wait for; two, the first section a second time.
    chain_case("one_pass", [kernel_pass(4)]),
    chain_case("two_passes", [kernel_pass(4)] * 2),
    chain_case("rows_4_4_4", [kernel_pass(4)] * 3),
    # A pass's last tile handed on by the next pass's first pack, and a unit a pass: that pack waits for the
    # hand-over at the start of the pass after, and that pass's last start value for the pack. The math thread hands
    # over ahead of its wait for the section, and reaches the wait before the section has its start values.
    chain_case("hand_over_ahead_of_wait", [Pass(8, done=False)] * 2 + [Pass(8)]),
    chain_case("done_at_end_unit_a_pass", [Pass(8, done=False)] * 4 + [Pass(8)]),
    chain_case("done_at_end", [kernel_pass(3, done=False)] * 4 + [kernel_pass(3)]),
    chain_case(
        "done_every_other",
        [kernel_pass(4, done=p % 2 == 1) for p in range(5)] + [kernel_pass(2)],
    ),
    # Sections taken from another tile than their first, up to the last tile of Dest.
    chain_case("first_tile_2", [kernel_pass(3)] * 3, first_tile=2),
    chain_case("first_tile_5", [Pass(3, own=1)] * 4, first_tile=5),
    chain_case("first_tile_6", [Pass(2)] * 4, first_tile=6),
    # The kernels' other shapes, by the tile-rows of each pass.
    chain_case("rows_1_x4", [kernel_pass(1)] * 4),
    chain_case("rows_2_x5", [kernel_pass(2)] * 5),
    chain_case("rows_3_x4", [kernel_pass(3)] * 4),
    chain_case("rows_4_x6", [kernel_pass(4)] * 6),
    # Passes that shrink and grow: units taken for tiles that get no start value, and tiles written with no unit.
    chain_case(
        "rows_4_3_2_1_2_3_4", [kernel_pass(rows) for rows in (4, 3, 2, 1, 2, 3, 4)]
    ),
    chain_case("rows_4_1_1_4_4_1", [kernel_pass(rows) for rows in (4, 1, 1, 4, 4, 1)]),
    # A unit for every tile but the last, a unit a pass, odd tile counts.
    chain_case("unit_a_tile", [Pass(8, own=6)] * 4),
    chain_case("unit_a_pass", [Pass(8)] * 4),
    chain_case(
        "odd_tiles",
        [Pass(5, own=3), Pass(3), Pass(7, own=5), Pass(3, own=1), Pass(5, own=2)],
    ),
    # Rows kept over several passes, and either row of a load first.
    chain_case("rows_kept", [kernel_pass(2, keep=p in (2, 3, 5)) for p in range(6)]),
    chain_case("lead_other", [kernel_pass(4, lead=p % 2) for p in range(1, 5)]),
    # One K step: every product is its accumulator's last.
    chain_case("one_k_step", [kernel_pass(rows) for rows in (4, 3, 2, 4)], kt=1),
    # Everything at once.
    chain_case(
        "mixed",
        [
            Pass(8, own=4),
            Pass(5, own=3, done=False, load=packed_rows(0, ROWS - 2)),
            Pass(2, lead=1),
            Pass(8, done=False, keep=True),
            Pass(7, own=3, lead=1, load=tile_first_rows(5, 0)),
            Pass(2, keep=True),
            Pass(6, own=4, done=False),
            Pass(4, own=2, lead=1),
        ],
    ),
]


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    case=runtime(CHAIN_CASES),
)
def test_dest_tile_chain_quasar(formats, case, boot_mode=BootMode.DEFAULT):
    _run_dest_tile_chain(formats, case, boot_mode)
