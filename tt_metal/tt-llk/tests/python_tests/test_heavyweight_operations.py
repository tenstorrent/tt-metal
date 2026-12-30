# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-side guards for the heavyweight golden's operation chains.

No kernel, no device. The chains decide which src format each unpack and Dest-feedback
step lands in when the caller does not name one, and that choice has to match what the
harness programs or the golden computes on values the kernel never saw.
"""

import dataclasses
import inspect
import itertools
import math
import warnings

import helpers.data_format_inference as data_format_inference
import helpers.golden_generator.heavyweight.operations.arch as arch_module
import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.data_format_inference import infer_unpack_out
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.data_transfer_blocks import Geometry
from helpers.golden_generator.heavyweight.operations import (
    BLACKHOLE,
    OP_SPECS,
    QUASAR,
    TOPK_INDEX_FORMAT,
    TOPK_XL_INDEX_FORMAT,
    WORMHOLE,
    Abs,
    Add,
    Addcdiv,
    Addcmul,
    BinarySfpu,
    BinopWithScalar,
    Chain,
    Clamp,
    Cumsum,
    DataCopyGolden,
    DataCopySpec,
    Dropout,
    EltwiseBinaryGolden,
    EltwiseBinaryReuseDestGolden,
    EltwiseBinarySpec,
    Ema,
    EmaChain,
    Exp,
    Extremum,
    Fill,
    FoldLayout,
    Golden,
    In,
    Lerp,
    Lrelu,
    Mac,
    MathFunction,
    MatmulGolden,
    MatmulLayout,
    MatmulSpec,
    MulReduceScalarSpec,
    Negative,
    Op,
    OpConfig,
    Out,
    PackEffects,
    ReduceGolden,
    ReduceSpec,
    Registers,
    ReluMax,
    ReluMin,
    ReshuffleRows,
    ReuseDestLayout,
    Rounding,
    RoundingOp,
    Scan,
    SfpuBinaryBcast,
    SfpuMaxPoolWithIndices,
    SfpuModel,
    SfpuMulBcastScalar,
    SfpuReduce,
    SfpuSpec,
    SnakeBeta,
    Signbit,
    Square,
    Swiglu,
    TopKDest,
    TopKSpec,
    TopKStage,
    TopKXLSpec,
    TwoPassMode,
    Typecast,
    UnaryFunction,
    UnaryMaxMin,
    Welfords,
    WelfordsLayout,
    WelfordsSlot,
    WelfordsTwoPass,
    Where,
    ZeroComp,
    ZeroCompare,
    get_golden,
    profile_for,
    xl_tiles_per_chunk,
)
from helpers.llk_params import (
    ApproximationMode,
    BcastKernel,
    BroadcastType,
    DataCopyType,
    DataLayout,
    DestAccumulation,
    DstRoundingMode,
    EltwiseBinaryReuseDestType,
    L1Accumulation,
    MathFidelity,
    MathOperation,
    ReduceDimension,
    ReducePool,
    TopKSortDirection,
    Transpose,
    VectorMode,
    format_dict,
)
from helpers.tile_constants import MAX_TILE_ELEMENTS
from helpers.tilize_untilize import tilize_block, untilize_block

TILE = MAX_TILE_ELEMENTS


def _elwmul(in_format, out_format, a, b, **kwargs):
    golden = EltwiseBinaryGolden(MathOperation.Elwmul, MathFidelity.HiFi4, arch=QUASAR)
    return golden.run(
        [torch.full((TILE,), a), torch.full((TILE,), b)],
        in_format,
        out_format,
        **kwargs,
    ).float()


def test_float32_input_under_a_float16_dest_unpacks_into_float16():
    """The harness lands Float32 in a Float16 src for a Float16 output, and that src
    flushes 2^-16 before the multiply. A Tf32 src would keep it and give 2^-14."""
    out = _elwmul(
        DataFormat.Float32,
        DataFormat.Float16,
        2.0**-16,
        4.0,
        dest_format=DataFormat.Float16,
    )
    assert out.tolist() == [0.0] * TILE


@pytest.mark.parametrize(
    "out_format, kwargs",
    [
        (DataFormat.Float16_b, dict(dest_format=DataFormat.Float16_b)),
        (DataFormat.Float32, dict(dest_acc=True)),
    ],
    ids=["float16_b_dest", "dest_acc"],
)
def test_float32_input_keeps_the_8_bit_exponent_range_otherwise(out_format, kwargs):
    out = _elwmul(DataFormat.Float32, out_format, 2.0**-16, 4.0, **kwargs)
    assert out.tolist() == [2.0**-14] * TILE


@pytest.mark.parametrize("arch", [QUASAR, WORMHOLE, BLACKHOLE], ids=lambda a: a.name)
def test_the_float32_src_family_matches_the_harness(arch):
    """The golden reads the family off Dest and the harness reads it off the
    output format. Two rules for one question, so they have to agree or the
    golden unpacks at a precision the device never used.

    The 16-bit Dest is the half worth spelling out. A Float32 input does not
    name its own family there, so left to derive one the golden refuses and
    every one of those rows is skipped rather than compared.
    """
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=arch)
    checked = {DestAccumulation.No: 0, DestAccumulation.Yes: 0}
    for out_format, dest_acc in itertools.product(
        (
            DataFormat.Float32,
            DataFormat.Float16,
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
        ),
        (DestAccumulation.No, DestAccumulation.Yes),
    ):
        dest_format = None
        if dest_acc is DestAccumulation.No:
            dest_format = (
                DataFormat.Float16
                if out_format is DataFormat.Float16
                else DataFormat.Float16_b
            )
        try:
            _, cfg = golden._make_config(
                DataFormat.Float32,
                out_format,
                operands=2,
                geometry=Geometry(num_faces=4, face_r_dim=16),
                dest_format=dest_format,
                dest_acc=dest_acc,
            )
        except ValueError:
            continue  # the pair has no legal Dest on this architecture
        assert golden._default_src_format(cfg, 0) is infer_unpack_out(
            DataFormat.Float32, out_format, dest_acc
        ), f"{arch.name} {out_format} dest_acc={dest_acc}"
        checked[dest_acc] += 1
    assert all(
        checked.values()
    ), f"{checked} on {arch.name}, so one Dest width went unchecked"


def test_the_wide_float_refusal_asks_for_something_run_can_take():
    """The refusal is advice, so every way out it names has to be reachable
    through `run`. It once named src_format, which `run` has no parameter for,
    so following it landed in the pack-effects TypeError instead."""
    golden = DataCopyGolden(arch=QUASAR)
    stimuli = torch.rand(TILE)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="does not determine the register family"
    ) as refusal:
        golden.run(stimuli, DataFormat.Float32, DataFormat.Float16_b)

    named = {
        word
        for word in ("dest_format", "dest_acc", "src_format")
        if word in str(refusal.value)
    }
    assert named <= set(inspect.signature(golden.run).parameters), (
        f"the refusal names {sorted(named)}, and run takes no "
        f"{sorted(named - set(inspect.signature(golden.run).parameters))}"
    )

    # Both ways out, actually taken.
    assert (
        golden.run(
            stimuli,
            DataFormat.Float32,
            DataFormat.Float16_b,
            dest_format=DataFormat.Float16_b,
        ).numel()
        == TILE
    )
    assert (
        golden.run(
            stimuli,
            DataFormat.Float32,
            DataFormat.Float32,
            dest_acc=DestAccumulation.Yes,
        ).numel()
        == TILE
    )


# ---------------------------------------------------------------------------
# reuse_dest block geometry


def _reuse_dest(tiles_a, tiles_b=None, layout=None):
    golden = EltwiseBinaryReuseDestGolden(
        MathOperation.Elwadd,
        MathFidelity.LoFi,
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        arch=QUASAR,
    )
    a = torch.cat([torch.full((TILE,), float(v)) for v in tiles_a])
    b = torch.cat([torch.full((TILE,), float(v)) for v in (tiles_b or tiles_a)])
    return golden.run([a, b], DataFormat.Float16_b, DataFormat.Float16_b, layout=layout)


@pytest.mark.parametrize(
    "tiles, layout, match",
    [
        # tile 2 would go unused
        ([1] * 3, ReuseDestLayout(inner_dim=2), "not a whole number of 2-tile blocks"),
        # would read tile 6
        (
            [1] * 6,
            ReuseDestLayout(inner_dim=2, output_tiles_in_block=2),
            "not a whole number of 4-tile blocks",
        ),
        ([1] * 2, ReuseDestLayout(inner_dim=0), "must be positive"),
        (
            [1] * 2,
            ReuseDestLayout(inner_dim=2, output_tiles_in_block=0),
            "must be positive",
        ),
        (
            [1] * 2,
            ReuseDestLayout(inner_dim=2, output_tiles_in_block=-1),
            "must be positive",
        ),
    ],
    ids=[
        "leftover_tile",
        "past_the_end",
        "zero_inner_dim",
        "zero_block",
        "negative_block",
    ],
)
def test_an_incomplete_reuse_dest_block_is_refused(tiles, layout, match):
    """`match` per case on purpose. Without it a non-positive block size still
    raises, but from decoding an empty tile slice rather than from the guard,
    so the case passes while pinning nothing."""
    with pytest.raises(ValueError, match=match):  # allow-pytest.raises: host-only test
        _reuse_dest(tiles, layout=layout)


def test_reuse_dest_takes_pre_packed_l1_images():
    """pack_stimuli exists so the device and the golden read the same bytes.
    The fold stages tiles the most intricately, so it is the one that most
    needs to take them rather than repack."""
    golden = EltwiseBinaryReuseDestGolden(
        MathOperation.Elwadd,
        MathFidelity.LoFi,
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        arch=QUASAR,
    )
    a = torch.cat([torch.full((TILE,), float(v)) for v in (1, 2, 10, 20)])
    b = torch.cat([torch.full((TILE,), float(v)) for v in (3, 4, 30, 40)])
    layout = ReuseDestLayout(inner_dim=2, output_tiles_in_block=2)
    from_tensors = golden.run(
        [a, b], DataFormat.Float16_b, DataFormat.Float16_b, layout=layout
    )
    images = golden.pack_stimuli([a, b], DataFormat.Float16_b)
    from_images = golden.run(
        images, DataFormat.Float16_b, DataFormat.Float16_b, layout=layout
    )
    assert torch.equal(from_tensors, from_images)


def test_reuse_dest_operands_must_match_in_size():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="differ in size"
    ):  # allow-pytest.raises: host-only test
        _reuse_dest([1] * 4, [1] * 2, layout=ReuseDestLayout(inner_dim=2))


@pytest.mark.parametrize(
    "reuse_dest_type, operands",
    [
        (EltwiseBinaryReuseDestType.DEST_TO_SRCA, 3),
        # Its chain reads only operand 0, so one operand would run.
        (EltwiseBinaryReuseDestType.DEST_TO_SRCB, 1),
    ],
    ids=["three_operands", "dest_to_srcB_one_operand"],
)
def test_reuse_dest_takes_exactly_two_operands(reuse_dest_type, operands):
    golden = EltwiseBinaryReuseDestGolden(
        MathOperation.Elwadd, MathFidelity.LoFi, reuse_dest_type, arch=QUASAR
    )
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="takes two operands"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [torch.ones(TILE)] * operands,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            layout=ReuseDestLayout(inner_dim=1),
        )


def test_a_complete_reuse_dest_block_folds_every_tile():
    """inner_dim=3, output_tiles_in_block=2: output j folds inputs j, j+2, j+4.

    DEST_TO_SRCA with Elwadd: Dest = seed(A[j]) + B[j], then Dest += B[j+2], then
    Dest += B[j+4]. Values are small integers, so every step is exact in bf16."""
    a = [1, 2, 10, 20, 100, 200]
    out = (
        _reuse_dest(a, a, layout=ReuseDestLayout(inner_dim=3, output_tiles_in_block=2))
        .float()
        .reshape(2, TILE)
    )
    assert out[0].unique().tolist() == [1 + 1 + 10 + 100]
    assert out[1].unique().tolist() == [2 + 2 + 20 + 200]


# ---------------------------------------------------------------------------
# Golden.run input geometry


def _eltwise_add(*operands, depth=1):
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=QUASAR)
    return golden.run(
        list(operands),
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        layout=FoldLayout(num_tiles_per_output=depth),
    )


@pytest.mark.parametrize("blocked", [False, True], ids=["one_tile", "blocked"])
@pytest.mark.parametrize("extra", [1, TILE // 2], ids=["one_datum", "half_tile"])
def test_a_trailing_partial_tile_is_refused_on_both_paths(blocked, extra):
    tiles = 2 if blocked else 1
    x = torch.ones(tiles * TILE + extra)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="whole number"
    ):  # allow-pytest.raises: host-only test
        _eltwise_add(x, x, depth=tiles)


@pytest.mark.parametrize("blocked", [False, True], ids=["one_tile", "blocked"])
def test_operands_of_different_sizes_are_refused(blocked):
    tiles = 2 if blocked else 1
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="differ in size"
    ):  # allow-pytest.raises: host-only test
        _eltwise_add(torch.ones(2 * TILE), torch.ones(TILE), depth=tiles)


def test_whole_tiles_still_run_on_both_paths():
    a, b = torch.full((2 * TILE,), 1.0), torch.full((2 * TILE,), 2.0)
    assert _eltwise_add(a[:TILE], b[:TILE]).float().unique().tolist() == [3.0]
    assert _eltwise_add(a, b, depth=2).float().unique().tolist() == [6.0]


# ---------------------------------------------------------------------------
# Asking for a golden


@pytest.mark.parametrize(
    "profile", [QUASAR, BLACKHOLE, WORMHOLE], ids=["Quasar", "Blackhole", "Wormhole"]
)
def test_the_architecture_name_is_not_a_second_copy_of_the_blocks_one(profile):
    """One spelling of the name, derived from the enum both sides already hold."""
    assert profile.name == profile.arch.name.capitalize()
    assert profile.name == profile.blocks().arch.l1.name


def test_get_golden_takes_the_run_time_architecture_handle():
    """`get_chip_architecture()` hands out a ChipArchitecture, so that has to be
    something `get_golden` accepts, or every call site has to hardcode."""
    at_run_time = get_chip_architecture()
    assert isinstance(at_run_time, ChipArchitecture)
    by_handle = get_golden(MatmulSpec(MathFidelity.LoFi), at_run_time)
    # profile_for(at_run_time), not a hardcoded QUASAR, which would hold only
    # when the runner happens to be that chip.
    by_name = get_golden(MatmulSpec(MathFidelity.LoFi), profile_for(at_run_time))
    assert by_handle.arch is by_name.arch
    assert profile_for(ChipArchitecture.BLACKHOLE) is BLACKHOLE
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not an architecture this package models"
    ):  # allow-pytest.raises: host-only test
        profile_for("quasar")


def test_an_operation_with_no_validation_row_is_refused_everywhere(monkeypatch):
    """The table is an allowlist. A new operation starts refused rather than
    claiming it has been checked on three architectures nobody ran it on."""
    monkeypatch.setattr(arch_module, "_MODELLED_ON", {})
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="modelled for nothing yet"
    ):  # allow-pytest.raises: host-only test
        get_golden(DataCopySpec(), QUASAR)


def test_every_operation_has_a_spec_matching_its_pipeline():
    """A spec field missing from the pipeline, or a pipeline argument with no
    spec field, would leave that argument at its default without a word."""
    assert sorted(spec.OP.name for spec in OP_SPECS) == sorted(op.name for op in Op)
    for spec in OP_SPECS:
        pipeline = arch_module._PIPELINES[spec.OP]
        taken = tuple(
            name
            for name in inspect.signature(pipeline.__init__).parameters
            if name not in ("self", "arch", "blocks")
        )
        assert tuple(f.name for f in dataclasses.fields(spec)) == taken, spec


@pytest.mark.parametrize("not_a_spec", [Op.Matmul, MathFidelity.LoFi, "Matmul"])
def test_get_golden_refuses_anything_but_a_spec(not_a_spec):
    """A bare `Op`, or anything else that is not a spec, has to fail, not
    build a pipeline with default arguments."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        TypeError, match="get_golden takes one of"
    ):  # allow-pytest.raises: host-only test
        get_golden(not_a_spec, QUASAR)


# ---------------------------------------------------------------------------
# Building a chain versus running one


@pytest.mark.parametrize(
    "spec, operands, dest_acc, depth",
    [
        (DataCopySpec(DataCopyType.A2D), 1, False, 1),
        (
            DataCopySpec(DataCopyType.B2D, transpose_dest_faces=Transpose.Yes),
            1,
            False,
            1,
        ),
        (DataCopySpec(DataCopyType.A2D, transpose_dest_faces=Transpose.No), 1, True, 1),
        (DataCopySpec(DataCopyType.A2D, broadcast=BroadcastType.Column), 1, False, 1),
        (
            EltwiseBinarySpec(MathOperation.Elwmul, MathFidelity.HiFi4),
            2,
            True,
            2,
        ),
        (
            EltwiseBinarySpec(
                MathOperation.Elwadd, MathFidelity.LoFi, BroadcastType.Row
            ),
            2,
            False,
            1,
        ),
    ],
    ids=[
        "datacopy",
        "transpose_dest",
        "transpose_dest_32bit",
        "bcast",
        "fold",
        "eltwise_bcast",
    ],
)
def test_running_every_tile_at_once_matches_a_tile_at_a_time(
    monkeypatch, spec, operands, dest_acc, depth
):
    """Output tiles are independent, so one step on all of them gives what a
    step per tile does."""
    generator = torch.Generator().manual_seed(29)
    stimuli = [
        (torch.rand(6 * MAX_TILE_ELEMENTS, generator=generator) * 8 - 4).to(
            torch.bfloat16
        )
        for _ in range(operands)
    ]

    def run():
        return get_golden(spec, QUASAR).run(
            stimuli,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            dest_acc=dest_acc,
            layout=FoldLayout(depth),
        )

    batched = run()
    monkeypatch.setattr(Golden, "packs_tiles_together", staticmethod(lambda cfg: False))
    assert torch.equal(batched, run())


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("pool_type", [ReducePool.Sum, ReducePool.Max], ids=str)
@pytest.mark.parametrize(
    "reduce_dim",
    [ReduceDimension.Column, ReduceDimension.Row, ReduceDimension.Scalar],
    ids=str,
)
def test_reducing_every_tile_at_once_matches_a_tile_at_a_time(
    monkeypatch, reduce_dim, pool_type, depth
):
    generator = torch.Generator().manual_seed(31)
    data = (torch.rand(4 * MAX_TILE_ELEMENTS, generator=generator) * 8 - 4).to(
        torch.bfloat16
    )
    golden = get_golden(ReduceSpec(reduce_dim, pool_type, MathFidelity.HiFi4), QUASAR)

    def run():
        return golden.run(
            [data, torch.ones(MAX_TILE_ELEMENTS, dtype=torch.bfloat16)],
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            layout=FoldLayout(depth),
        )

    batched = run()
    monkeypatch.setattr(Golden, "packs_tiles_together", staticmethod(lambda cfg: False))
    assert torch.equal(batched, run())


def _int8_config(golden, layout=None):
    _, cfg = golden._make_config(
        DataFormat.Int8,
        DataFormat.Int8,
        operands=2,
        geometry=Geometry(num_faces=4, face_r_dim=16),
        layout=layout,
        dest_format=None,
        dest_acc=True,
    )
    return cfg


def test_building_a_chain_does_not_warn_and_running_one_warns_once(monkeypatch):
    """`last_chain` invites rebuilding a chain to look at it, which should be free.

    Running warns once per run, however many tiles the fold has.
    """
    golden = EltwiseBinaryGolden(MathOperation.Elwmul, MathFidelity.HiFi4, arch=QUASAR)
    said = []
    monkeypatch.setattr(
        golden.blocks, "fpu_warn_split_unmodelled", lambda label: said.append(label)
    )
    cfg = _int8_config(golden, FoldLayout(num_tiles_per_output=4))
    golden.build_chain(cfg)
    golden.build_chain(cfg)
    assert said == []
    golden.chain_for(cfg)
    assert said == ["eltwise:elwmul"]


@pytest.mark.parametrize(
    "make, layout",
    [
        (
            lambda: EltwiseBinaryGolden(
                MathOperation.Elwmul, MathFidelity.LoFi, arch=QUASAR
            ),
            FoldLayout(num_tiles_per_output=2),
        ),
        (
            lambda: MatmulGolden(MathFidelity.LoFi, arch=QUASAR),
            MatmulLayout(kt_dim=4),
        ),
    ]
    + [
        (
            lambda reuse_dest_type=reuse_dest_type: EltwiseBinaryReuseDestGolden(
                MathOperation.Elwmul,
                MathFidelity.LoFi,
                reuse_dest_type=reuse_dest_type,
                arch=QUASAR,
            ),
            ReuseDestLayout(inner_dim=4),
        )
        for reuse_dest_type in (
            EltwiseBinaryReuseDestType.DEST_TO_SRCA,
            EltwiseBinaryReuseDestType.DEST_TO_SRCB,
        )
    ],
    ids=["eltwise", "matmul", "reuse_dest_srcA", "reuse_dest_srcB"],
)
def test_run_packs_each_operand_once_however_the_chain_reads_it(
    monkeypatch, make, layout
):
    """Each operand is packed once and sliced, not repacked per tile."""
    golden = make()
    packed = []
    original = golden.blocks.pack_to_l1
    monkeypatch.setattr(
        golden.blocks,
        "pack_to_l1",
        lambda *a, **k: (packed.append(1), original(*a, **k))[1],
    )
    values = torch.arange(TILE * 4, dtype=torch.float32) % 7 - 3
    golden.run(
        [values, values],
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        dense_layout=True,
        layout=layout,
    )
    assert len(packed) == 2


# ---------------------------------------------------------------------------
# Golden.l1_to_dest


@pytest.mark.parametrize(
    "arch", [QUASAR, BLACKHOLE, WORMHOLE], ids=["Quasar", "Blackhole", "Wormhole"]
)
@pytest.mark.parametrize(
    "l1_format", [DataFormat.Float32, DataFormat.Int32], ids=["Float32", "Int32"]
)
def test_the_l1_to_dest_step_widens_dest_for_a_32_bit_format(arch, l1_format):
    """A 32-bit Dest is the only Dest this step is for, so it has to ask for one.

    Left at the default, `dest_acc` is False and the unpacker refuses the pair
    as a caller widening a 16-bit Dest.
    """
    geometry = Geometry(num_faces=4, face_r_dim=16)
    golden = DataCopyGolden(arch=arch)
    _, cfg = golden._make_config(
        l1_format,
        l1_format,
        operands=1,
        geometry=geometry,
        dest_format=None,
        dest_acc=True,
    )
    chain = Chain([golden.l1_to_dest(cfg), golden.dest_to_l1(cfg, into=Out())])
    values = torch.arange(TILE, dtype=torch.float32) - TILE // 2
    l1 = golden.blocks.pack_to_l1(values, l1_format, geometry=geometry)
    out = chain.run(Registers({In(0): l1}), result=Out())
    back = golden.blocks.unpack_from_l1(out, l1_format, geometry=geometry).float()
    assert torch.equal(back, values)


# ---------------------------------------------------------------------------
# Golden.run_l1 inputs


def _config(golden, operands, layout=None):
    _, cfg = golden._make_config(
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        operands=operands,
        geometry=Geometry(num_faces=4, face_r_dim=16),
        layout=layout,
        dest_format=None,
        dest_acc=False,
    )
    return cfg


def _l1(golden, value):
    return golden.blocks.pack_to_l1(
        torch.full((TILE,), float(value)), DataFormat.Float16_b
    )


def _unpacked(golden, l1):
    return (
        golden.blocks.unpack_from_l1(l1, DataFormat.Float16_b).float().unique().tolist()
    )


def test_run_l1_takes_a_sequence_for_a_single_tile_chain():
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=QUASAR)
    out = golden.run_l1([_l1(golden, 1), _l1(golden, 2)], _config(golden, 2))
    assert _unpacked(golden, out) == [3.0]


def test_run_l1_takes_named_tile_slots_for_a_folding_chain():
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=QUASAR)
    buffers = {
        golden.source(0, 0): _l1(golden, 1),
        golden.source(1, 0): _l1(golden, 2),
        golden.source(0, 1): _l1(golden, 10),
        golden.source(1, 1): _l1(golden, 20),
    }
    out = golden.run_l1(buffers, _config(golden, 2, FoldLayout(num_tiles_per_output=2)))
    assert _unpacked(golden, out) == [33.0]


def test_run_l1_takes_the_reuse_dest_seed_as_operand_0s_own_tile():
    golden = EltwiseBinaryReuseDestGolden(
        MathOperation.Elwadd,
        MathFidelity.LoFi,
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        arch=QUASAR,
    )
    # DEST_TO_SRCA feeds A back from Dest, so the chain reads only the seed and B.
    buffers = {
        golden.source(0, 0): _l1(golden, 1),
        golden.source(1, 0): _l1(golden, 2),
        golden.source(1, 1): _l1(golden, 20),
    }
    out = golden.run_l1(buffers, _config(golden, 2, ReuseDestLayout(inner_dim=2)))
    # Dest = seed + B0, then Dest += B1: 1 + 2 + 20.
    assert _unpacked(golden, out) == [23.0]


def test_the_reuse_dest_seed_truncates_into_a_16_bit_dest():
    """The seed is a MOVA2D, so 1 + 2^-8 + 2^-10 lands in a bf16 Dest as 1.0
    where rounding would give 1 + 2^-7. Adding zero keeps it."""
    golden = EltwiseBinaryReuseDestGolden(
        MathOperation.Elwadd,
        MathFidelity.LoFi,
        EltwiseBinaryReuseDestType.DEST_TO_SRCA,
        arch=QUASAR,
    )
    out = golden.run(
        [torch.full((TILE,), 1.0 + 2**-8 + 2**-10), torch.zeros(TILE)],
        DataFormat.Float32,
        DataFormat.Float16_b,
        dest_format=DataFormat.Float16_b,
        layout=ReuseDestLayout(inner_dim=1),
    )
    assert out.flatten().float().tolist() == [1.0] * TILE


def test_run_l1_names_the_inputs_a_sequence_cannot_supply():
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="missing.*in0_t1"
    ):  # allow-pytest.raises: host-only test
        golden.run_l1(
            [_l1(golden, 1), _l1(golden, 2)],
            _config(golden, 2, FoldLayout(num_tiles_per_output=2)),
        )


def test_run_l1_refuses_a_buffer_the_chain_never_reads():
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=QUASAR)
    buffers = [_l1(golden, 1), _l1(golden, 2), _l1(golden, 3)]
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="never reads.*in2"
    ):  # allow-pytest.raises: host-only test
        golden.run_l1(buffers, _config(golden, 2))


def test_run_l1_refuses_a_config_without_the_ops_layout():
    """A hand-built matmul config left at the default FoldLayout has no
    ct_dim, so it is refused up front rather than failing mid-build."""
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    cfg = OpConfig(
        in_formats=[DataFormat.Float16_b] * 2,
        out_format=DataFormat.Float16_b,
        dest_format=DataFormat.Float16_b,
        geometry=Geometry(num_faces=4, face_r_dim=16),
    )
    with pytest.raises(  # allow-pytest.raises: host-only test
        TypeError, match="needs cfg.layout to be a MatmulLayout, got FoldLayout"
    ):  # allow-pytest.raises: host-only test
        golden.run_l1([_l1(golden, 1), _l1(golden, 2)], cfg)


# ---------------------------------------------------------------------------
# MatmulGolden


def _tilize(matrix):
    """A logical 32x32 matrix as the face-ordered tile a src register holds."""
    return tilize_block(
        matrix.reshape(-1).float(),
        stimuli_format=DataFormat.Float32,
        dimensions=[32, 32],
        tile_dimensions=[32, 32],
    ).flatten()


def _untilize(values):
    return untilize_block(
        values.float(),
        stimuli_format=DataFormat.Float32,
        dimensions=[32, 32],
        tile_dimensions=[32, 32],
    ).reshape(32, 32)


def test_matmul_computes_arg0_at_arg1_not_its_transpose():
    """Operand routing and product order have to agree, and both are load-bearing.

    `OPERAND_REGISTERS` puts arg0 in SrcB and `_product` computes SrcB @ SrcA.
    Flipping one without the other transposes the result into something wrong
    but still plausible. A non-symmetric operand is what tells the two apart.
    """
    # Small integers and a one-hot shift, so every product is exact and this
    # tests operand order rather than the fidelity split.
    a = torch.arange(1.0, 32 * 32 + 1).reshape(32, 32) % 7 - 3
    b = torch.eye(32).roll(1, dims=1)
    out = MatmulGolden(MathFidelity.HiFi4, arch=QUASAR).run(
        [_tilize(a), _tilize(b)],
        DataFormat.Float32,
        DataFormat.Float32,
        dest_acc=True,
    )
    got = _untilize(out.flatten())
    assert torch.equal(got, a @ b), "not arg0 @ arg1"
    assert not torch.equal(got, b @ a), "operands are interchangeable here"


def test_matmul_writes_dest_once_per_k_face_per_phase():
    """One MVMUL is D[8,16] += B[8,16] * A[16,16], so a 32-wide K takes two,
    and the MOP nests them inside the fidelity loop (phase-outer, K-face-inner).
    Summing all 32 K terms before one Dest write would drop a rounding per phase."""
    golden = MatmulGolden(MathFidelity.HiFi4, arch=QUASAR)
    # Float32, so every phase is issued. A narrow src collapses the schedule,
    # which would leave this asserting the nesting of a loop that ran once.
    golden.run(
        [torch.ones(TILE)] * 2, DataFormat.Float32, DataFormat.Float32, dest_acc=True
    )
    math_steps = [s.name for s in golden.last_chain if s.name.startswith("matmul")]
    assert math_steps == [
        f"matmul[p{p}k{k}]" + ("+=" if (p, k) != (0, 0) else "")
        for p in range(4)
        for k in range(2)
    ]


@pytest.mark.parametrize(
    "l1_format, phases",
    [(DataFormat.Float32, 4), (DataFormat.Float16_b, 1), (DataFormat.MxFp8R, 1)],
    ids=["Float32", "Float16_b", "MxFp8R"],
)
def test_a_pipeline_runs_the_phases_its_own_src_formats_schedule(l1_format, phases):
    """The schedule is per src register, so a pipeline hands its own src formats
    over rather than looping on the fidelity alone. An MX input is the case that
    makes the point: it reaches the FPU as Float16_b whatever its L1 name.
    """
    kwargs = {"dest_acc": True} if l1_format is DataFormat.Float32 else {}
    eltwise = EltwiseBinaryGolden(MathOperation.Elwmul, MathFidelity.HiFi4, arch=QUASAR)
    eltwise.run([torch.ones(TILE)] * 2, l1_format, l1_format, **kwargs)
    assert (
        sum(1 for s in eltwise.last_chain if s.name.startswith("eltwise:elwmul"))
        == phases
    )

    matmul = MatmulGolden(MathFidelity.HiFi4, arch=QUASAR)
    matmul.run([torch.ones(TILE)] * 2, l1_format, l1_format, **kwargs)
    # One Dest write per (phase, K face), so the K faces multiply the phases.
    assert (
        sum(1 for s in matmul.last_chain if s.name.startswith("matmul")) == phases * 2
    )


def test_a_float32_input_on_a_16_bit_dest_runs_one_phase():
    """A Float32 input with a Float16_b Dest lands in a Float16_b src, which
    carries no low mantissa bits, so Quasar issues one phase at any fidelity.

    Looping on the fidelity instead adds the lo*hi, hi*lo and lo*lo terms the
    device never computes. This operand is the case that shows it: squaring
    1 + 2**-8 + 2**-9 gave 1 + 2**-6 against the device's 1.0.
    """
    value = 1.0 + 2**-8 + 2**-9
    operands = [torch.full((TILE,), value)] * 2
    results = {}
    for fidelity in (MathFidelity.LoFi, MathFidelity.HiFi4):
        golden = EltwiseBinaryGolden(MathOperation.Elwmul, fidelity, arch=QUASAR)
        results[fidelity] = golden.run(
            operands,
            DataFormat.Float32,
            DataFormat.Float16_b,
            dest_format=DataFormat.Float16_b,
        )
    assert torch.equal(results[MathFidelity.HiFi4], results[MathFidelity.LoFi])
    assert results[MathFidelity.HiFi4].flatten()[0].item() == 1.0


def test_matmul_refuses_a_tile_that_is_not_32x32():
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="one 32x32 tile at a time"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [torch.ones(512)] * 2,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            num_faces=2,
        )


def _tilize_grid(matrix):
    """A logical matrix as row-major 32x32 tiles, the order the kernel indexes."""
    return tilize_block(
        matrix.reshape(-1).float(),
        stimuli_format=DataFormat.Float32,
        dimensions=list(matrix.shape),
        tile_dimensions=[32, 32],
    ).flatten()


def _untilize_grid(values, rows, cols):
    return untilize_block(
        values.float(),
        stimuli_format=DataFormat.Float32,
        dimensions=[rows, cols],
        tile_dimensions=[32, 32],
    ).reshape(rows, cols)


def test_a_multi_tile_integer_matmul_is_exact():
    """Int8 into an Int32 Dest never rounds, so any mis-indexed tile shows.

    Non-square on every axis, so swapped strides cannot cancel out."""
    torch.manual_seed(0)
    rt, ct, kt = 2, 3, 4
    a = torch.randint(-127, 128, (rt * 32, kt * 32)).float()
    b = torch.randint(-127, 128, (kt * 32, ct * 32)).float()
    out = MatmulGolden(MathFidelity.LoFi, arch=QUASAR).run(
        [_tilize_grid(a), _tilize_grid(b)],
        DataFormat.Int8,
        DataFormat.Int32,
        layout=MatmulLayout(rt_dim=rt, ct_dim=ct, kt_dim=kt),
        dest_acc=True,
    )
    assert torch.equal(_untilize_grid(out.flatten(), rt * 32, ct * 32), a @ b)


def test_matmul_k_tiles_are_outermost_and_only_the_first_write_replaces():
    """K tile nests outside phase and K face, and Dest accumulates across K."""
    golden = MatmulGolden(MathFidelity.HiFi4, arch=QUASAR)
    golden.run(
        [torch.ones(2 * TILE)] * 2,
        DataFormat.Float32,
        DataFormat.Float32,
        layout=MatmulLayout(kt_dim=2),
        dest_acc=True,
    )
    math_steps = [s.name for s in golden.last_chain if s.name.startswith("matmul")]
    assert math_steps == [
        f"matmul[t{t}p{p}k{k}]" + ("+=" if (t, p, k) != (0, 0, 0) else "")
        for t in range(2)
        for p in range(4)
        for k in range(2)
    ]


def test_a_16_bit_dest_rounds_between_k_tiles():
    """A 16-bit Dest rounds after each K tile.

    LoFi is one phase, and the second K face of each tile is zero, so each K
    tile is one rounding write and the golden must match the reference
    exactly. The reference differs from rounding once, so a golden that kept
    Dest wide until the last K tile fails."""
    torch.manual_seed(1)
    kt = 2
    a = torch.rand(32, kt * 32).bfloat16().float()
    for k in range(kt):
        a[:, k * 32 + 16 : (k + 1) * 32] = 0
    b = torch.rand(kt * 32, 32).bfloat16().float()
    out = MatmulGolden(MathFidelity.LoFi, arch=QUASAR).run(
        [_tilize_grid(a), _tilize_grid(b)],
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        layout=MatmulLayout(kt_dim=kt),
    )
    got = _untilize_grid(out.flatten(), 32, 32)
    per_k_tile = torch.zeros(32, 32, dtype=torch.float64)
    for k in range(kt):
        span = slice(k * 32, (k + 1) * 32)
        partial = a[:, span].double() @ b[span, :].double()
        per_k_tile = (per_k_tile + partial).float().bfloat16().double()
    once = (a.double() @ b.double()).float().bfloat16().float()
    assert not torch.equal(per_k_tile.float(), once), "stimuli never round mid-K"
    assert torch.equal(got, per_k_tile.float())


def test_matmul_refuses_operands_that_do_not_fit_the_layout():
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="needs \\[2, 6\\]"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [torch.ones(2 * TILE), torch.ones(2 * TILE)],
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            layout=MatmulLayout(rt_dim=1, ct_dim=3, kt_dim=2),
        )


def test_run_refuses_another_ops_layout():
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        TypeError, match="takes a FoldLayout layout, got MatmulLayout"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [torch.ones(TILE)] * 2,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            layout=MatmulLayout(kt_dim=2),
        )


def test_matmul_fidelity_changes_the_answer():
    """LoFi keeps 7 mantissa bits of each operand, HiFi4 all four phases, so a
    product needing the low bits must differ between them."""
    torch.manual_seed(0)
    a = torch.randn(32, 32)
    b = torch.randn(32, 32)
    runs = {
        fid: MatmulGolden(fid, arch=QUASAR).run(
            [_tilize(a), _tilize(b)],
            DataFormat.Float32,
            DataFormat.Float32,
            dest_acc=True,
        )
        for fid in (MathFidelity.LoFi, MathFidelity.HiFi4)
    }
    assert not torch.equal(runs[MathFidelity.LoFi], runs[MathFidelity.HiFi4])
    exact = a @ b
    assert (_untilize(runs[MathFidelity.HiFi4].flatten()) - exact).abs().max() < (
        _untilize(runs[MathFidelity.LoFi].flatten()) - exact
    ).abs().max()


# ---------------------------------------------------------------------------
# DataCopyGolden, the architecture bindings, and chain checking


@pytest.mark.parametrize(
    "arch", [QUASAR, BLACKHOLE, WORMHOLE], ids=["Quasar", "Blackhole", "Wormhole"]
)
def test_datacopy_round_trips_its_input(arch):
    """The only test that runs DataCopyGolden's own chain, so the architectures
    `_MODELLED_ON` claims for it are the ones this is parametrized over."""
    golden = DataCopyGolden(arch=arch)
    out = golden.run(
        [torch.full((TILE,), 1.5)], DataFormat.Float16_b, DataFormat.Float16_b
    )
    assert out.flatten().tolist() == [1.5] * TILE
    # The other half of the branch below: a 16-bit input does go through SrcA.
    assert [step.name for step in golden.last_chain] == [
        "l1_to_srcA(in0)",
        "datacopy",
        "dest_to_l1(out)",
    ]


@pytest.mark.parametrize(
    "arch", [QUASAR, BLACKHOLE, WORMHOLE], ids=["Quasar", "Blackhole", "Wormhole"]
)
@pytest.mark.parametrize(
    "l1_format", [DataFormat.Float32, DataFormat.Int32], ids=["Float32", "Int32"]
)
def test_a_32_bit_datacopy_at_dest_acc_bypasses_the_src_register(arch, l1_format):
    """`unpacks_to_dest` says a 32-bit input at dest_acc=Yes goes straight to
    Dest. Routed through SrcA instead, a Float32 loses the 13 mantissa bits the
    src family cannot hold and an Int32 is refused, so a valid config raises.
    """
    values = (
        torch.full((TILE,), 1.0 + 2**-20)
        if l1_format is DataFormat.Float32
        else torch.full((TILE,), 123456789, dtype=torch.int32)
    )
    golden = DataCopyGolden(arch=arch)
    out = golden.run([values], l1_format, l1_format, dest_acc=True)
    assert [step.name for step in golden.last_chain] == [
        "l1_to_dest(in0)",
        "dest_to_l1(out)",
    ]
    assert out.flatten().float().tolist() == values.flatten().float().tolist()


@pytest.mark.parametrize(
    "data_copy_type, register",
    [(DataCopyType.A2D, "srcA"), (DataCopyType.B2D, "srcB")],
    ids=["A2D", "B2D"],
)
def test_a_named_src_register_keeps_a_32_bit_datacopy_off_the_direct_path(
    data_copy_type, register
):
    """The Quasar datacopy kernel always copies through SrcA or SrcB, so a
    Float32 at dest_acc=Yes lands in Tf32 and loses the bits the direct path
    keeps."""
    golden = get_golden(DataCopySpec(data_copy_type), QUASAR)
    out = golden.run(
        [torch.full((TILE,), 1.0 + 2**-20)],
        DataFormat.Float32,
        DataFormat.Float32,
        dest_acc=True,
    )
    assert [step.name for step in golden.last_chain] == [
        f"l1_to_{register}(in0)",
        "datacopy",
        "dest_to_l1(out)",
    ]
    assert out.flatten().tolist() == [1.0] * TILE


@pytest.mark.parametrize(
    "data_copy_type", [DataCopyType.A2D, DataCopyType.B2D], ids=["A2D", "B2D"]
)
def test_a_datacopy_into_a_16_bit_dest_truncates(data_copy_type):
    """A MOV into a bf16 Dest drops the low bits. 1 + 2^-8 + 2^-10 survives
    Tf32 and would round up to 1 + 2^-7, but lands as 1.0."""
    out = get_golden(DataCopySpec(data_copy_type), QUASAR).run(
        [torch.full((TILE,), 1.0 + 2**-8 + 2**-10)],
        DataFormat.Float32,
        DataFormat.Float16_b,
        dest_format=DataFormat.Float16_b,
    )
    assert out.flatten().float().tolist() == [1.0] * TILE


def test_a_datacopy_rounds_where_the_mov_is_unmeasured():
    """Blackhole does not set mov_truncates, so a Float16 copy, 10 bits in the
    src register, rounds up into a bf16 Dest."""
    out = get_golden(DataCopySpec(DataCopyType.A2D), BLACKHOLE).run(
        [torch.full((TILE,), 1.0 + 2**-8 + 2**-10)],
        DataFormat.Float16,
        DataFormat.Float16_b,
        dest_format=DataFormat.Float16_b,
    )
    assert out.flatten().float().tolist() == [1.0 + 2**-7] * TILE


@pytest.mark.parametrize(
    "data_copy_type, tile_dimensions",
    [
        (DataCopyType.A2D, (32, 32)),
        (DataCopyType.B2D, (32, 32)),
        (DataCopyType.A2D, (1, 32)),
        (DataCopyType.A2D, (8, 32)),
    ],
    ids=["A2D-32x32", "B2D-32x32", "A2D-1x32", "A2D-8x32"],
)
def test_a_tilize_copy_reorders_whole_rows_into_tiles(data_copy_type, tile_dimensions):
    """Two rows of two tiles, held row-major in L1, come out tile by tile."""
    tile_rows, tile_cols = tile_dimensions
    num_faces = 4 if tile_rows == 32 else 2
    face_r_dim = tile_rows // 2 if num_faces == 4 else tile_rows
    dims = [2 * tile_rows, 2 * tile_cols]
    rows = torch.arange(dims[0] * dims[1], dtype=torch.float32)
    golden = get_golden(DataCopySpec(data_copy_type, tilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli(
        [rows], DataFormat.Float16_b, num_faces=num_faces, face_r_dim=face_r_dim
    )
    out = golden.run(
        image,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
    )
    expected = tilize_block(
        rows.to(torch.bfloat16).float(),
        dims,
        stimuli_format=DataFormat.Float32,
        tile_dimensions=list(tile_dimensions),
    )
    assert torch.equal(out.flatten().float(), expected.flatten())


def test_a_tilize_of_32x16_tiles_stacks_their_two_faces():
    """A 32x16 tile's faces sit in one column, so a tile takes 32 rows of 16."""
    dims = [32, 32]
    rows = torch.arange(dims[0] * dims[1], dtype=torch.float32)
    golden = get_golden(DataCopySpec(DataCopyType.A2D, tilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([rows], DataFormat.Float16_b, num_faces=2)
    out = golden.run(
        image,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        num_faces=2,
        num_faces_r_dim=2,
    )
    expected = tilize_block(
        rows.to(torch.bfloat16).float(),
        dims,
        stimuli_format=DataFormat.Float32,
        tile_dimensions=[32, 16],
    )
    assert torch.equal(out.flatten().float(), expected.flatten())


def test_a_tilize_of_32_bit_unpacks_straight_to_dest():
    """Float32 at dest_acc tilizes on its way to Dest and keeps every bit."""
    rows = torch.arange(2 * TILE, dtype=torch.float32) + 2**-20
    golden = get_golden(DataCopySpec(tilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([rows], DataFormat.Float32)
    out = golden.run(image, DataFormat.Float32, DataFormat.Float32, dest_acc=True)
    assert golden.last_chain.steps[0].name == "l1_to_dest(in0..in0_t1)"
    expected = tilize_block(rows, [32, 64], stimuli_format=DataFormat.Float32)
    assert torch.equal(out.flatten(), expected.flatten())


def test_a_tilize_keeps_each_mx_datum_on_its_stored_row_scale():
    """An MX block shares a scale across 32 datums of one stored row. Tilizing
    reads each datum with its own row's scale, so a row of large values does not
    coarsen the small ones that land beside them in a tile."""
    rows = torch.full((32, 64), 0.0078125)
    rows[0, :32] = 96.0
    golden = get_golden(DataCopySpec(DataCopyType.A2D, tilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([rows.flatten()], DataFormat.MxFp8R)
    dest = []
    golden.run(image, DataFormat.MxFp8R, DataFormat.Float16_b, dest_out=dest)
    tiles = torch.cat(dest).reshape(2, 32, 32)
    # Tile 0 face 0 row 0 holds the large values, row 1 the small ones intact.
    assert tiles[0, 0, :16].tolist() == [96.0] * 16
    assert tiles[0, 0, 16:32].tolist() == [0.0078125] * 16


def test_a_tilize_refuses_an_input_that_is_not_whole_rows():
    golden = get_golden(DataCopySpec(DataCopyType.A2D, tilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([torch.ones(3 * TILE)], DataFormat.Float16_b)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not whole rows"
    ):  # allow-pytest.raises: host-only test
        golden.run(image, DataFormat.Float16_b, DataFormat.Float16_b)


@pytest.mark.parametrize(
    "tile_dimensions", [(32, 32), (1, 32), (8, 32)], ids=["32x32", "1x32", "8x32"]
)
def test_an_untilize_copy_writes_tiles_back_as_whole_rows(tile_dimensions):
    """Two rows of two tiles come out of the packer row-major."""
    tile_rows, tile_cols = tile_dimensions
    num_faces = 4 if tile_rows == 32 else 2
    face_r_dim = tile_rows // 2 if num_faces == 4 else tile_rows
    dims = [2 * tile_rows, 2 * tile_cols]
    rows = torch.arange(dims[0] * dims[1], dtype=torch.float32)
    tiles = tilize_block(
        rows,
        dims,
        stimuli_format=DataFormat.Float32,
        tile_dimensions=list(tile_dimensions),
    )
    golden = get_golden(DataCopySpec(DataCopyType.A2D, untilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli(
        [tiles.flatten()],
        DataFormat.Float16_b,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
    )
    out = golden.run(
        image,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
    )
    assert torch.equal(out.flatten().float(), rows.to(torch.bfloat16).float())


def test_an_untilize_of_32_bit_unpacks_straight_to_dest():
    """Float32 at dest_acc goes to Dest whole and untilizes on the way out."""
    rows = torch.arange(2 * TILE, dtype=torch.float32) + 2**-20
    tiles = tilize_block(rows, [32, 64], stimuli_format=DataFormat.Float32)
    golden = get_golden(DataCopySpec(untilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([tiles.flatten()], DataFormat.Float32)
    out = golden.run(image, DataFormat.Float32, DataFormat.Float32, dest_acc=True)
    assert torch.equal(out.flatten(), rows)


def test_an_untilize_shares_each_mx_scale_across_one_row():
    """The packer encodes MX after the untilize, so a block is 32 datums of one
    row. Face 0 row 0 of tile 0 holds large values. In tile order its block
    would also hold face 0 row 1 and flush it. In row order that row has its own
    block and stays intact."""
    small = 2.0**-12
    tiles = torch.full((2, 32, 32), small)
    tiles[0, 0, :16] = 96.0
    golden = get_golden(DataCopySpec(DataCopyType.A2D, untilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([tiles.flatten()], DataFormat.Float16_b)
    out = golden.run(image, DataFormat.Float16_b, DataFormat.MxFp8R)
    rows = out.flatten().float().reshape(32, 64)
    assert rows[0, :16].tolist() == [96.0] * 16
    assert rows[1].tolist() == [small] * 64


def test_an_untilize_refuses_tiles_that_are_not_whole_rows():
    golden = get_golden(DataCopySpec(DataCopyType.A2D, untilize_ct_dim=2), QUASAR)
    (image,) = golden.pack_stimuli([torch.ones(3 * TILE)], DataFormat.Float16_b)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not whole rows"
    ):  # allow-pytest.raises: host-only test
        golden.run(image, DataFormat.Float16_b, DataFormat.Float16_b)


def test_a_uint16_copy_keeps_every_bit_on_quasar():
    """Quasar has no UInt16 encoding. A UInt16 rides the Int16 datapath as raw
    bits, so values with bit 15 set come back unchanged."""
    values = torch.tensor([0x8000, 0x8001, 0xFFFF, 0x7FFF] * (TILE // 4))
    golden = get_golden(DataCopySpec(DataCopyType.A2D), QUASAR)
    (image,) = golden.pack_stimuli([values], DataFormat.UInt16)
    out = golden.run(image, DataFormat.UInt16, DataFormat.UInt16)
    assert out.flatten().tolist() == values.tolist()


def _tile_transposed(values):
    """Each 32x32 tile of `values`, in face order, transposed as a matrix."""
    return torch.cat([_tilize(_untilize(tile).T) for tile in values.reshape(-1, TILE)])


def _within_faces_transposed(values):
    """Each 16x16 face transposed, the faces left where they are."""
    return values.reshape(-1, 16, 16).transpose(-1, -2).reshape(-1)


@pytest.mark.parametrize("data_copy_type", [DataCopyType.A2D, DataCopyType.B2D])
def test_a_transposed_copy_transposes_every_tile(data_copy_type):
    values = torch.arange(2 * TILE, dtype=torch.float32)
    golden = get_golden(DataCopySpec(data_copy_type, transpose=Transpose.Yes), QUASAR)
    (image,) = golden.pack_stimuli([values], DataFormat.Float16_b)
    out = golden.run(image, DataFormat.Float16_b, DataFormat.Float16_b)
    expected = _tile_transposed(values.to(torch.bfloat16).float())
    assert torch.equal(out.flatten().float(), expected)


def test_a_transposed_copy_refuses_to_unpack_straight_to_dest():
    golden = get_golden(DataCopySpec(transpose=Transpose.Yes), QUASAR)
    (image,) = golden.pack_stimuli([torch.ones(TILE)], DataFormat.Float32)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="only into a src register"
    ):  # allow-pytest.raises: host-only test
        golden.run(image, DataFormat.Float32, DataFormat.Float32, dest_acc=True)


@pytest.mark.parametrize(
    "faces, transposed",
    [(Transpose.No, _within_faces_transposed), (Transpose.Yes, _tile_transposed)],
    ids=["within-faces", "whole-tile"],
)
def test_a_dest_transpose_swaps_faces_only_when_asked(faces, transposed):
    values = torch.arange(2 * TILE, dtype=torch.float32)
    golden = get_golden(
        DataCopySpec(DataCopyType.A2D, transpose_dest_faces=faces), QUASAR
    )
    (image,) = golden.pack_stimuli([values], DataFormat.Float16_b)
    out = golden.run(image, DataFormat.Float16_b, DataFormat.Float16_b)
    expected = transposed(values.to(torch.bfloat16).float())
    assert torch.equal(out.flatten().float(), expected)


def test_a_dest_transpose_keeps_every_bit_of_a_32_bit_dest():
    """The kernel moves a 32-bit datum as two halves, so a value no src
    register could hold survives the round trip."""
    values = torch.arange(TILE, dtype=torch.int32) * 1000 - 500_000
    golden = get_golden(DataCopySpec(transpose_dest_faces=Transpose.Yes), QUASAR)
    (image,) = golden.pack_stimuli([values], DataFormat.Int32)
    out = golden.run(image, DataFormat.Int32, DataFormat.Int32, dest_acc=True)
    assert golden.last_chain.steps[0].name == "l1_to_dest(in0)"
    expected = _tile_transposed(values.double()).to(torch.int64)
    assert out.flatten().to(torch.int64).tolist() == expected.tolist()


def test_a_dest_transpose_refuses_a_tile_smaller_than_32x32():
    golden = get_golden(
        DataCopySpec(DataCopyType.A2D, transpose_dest_faces=Transpose.No), QUASAR
    )
    (image,) = golden.pack_stimuli(
        [torch.ones(2 * 16 * 16)], DataFormat.Float16_b, num_faces=2
    )
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="full 32x32 tiles only"
    ):  # allow-pytest.raises: host-only test
        golden.run(image, DataFormat.Float16_b, DataFormat.Float16_b, num_faces=2)


def _broadcast_matrix(matrix, broadcast_type):
    """A 32x32 matrix broadcast the way a full tile is: row 0, column 0 or
    the first datum, repeated."""
    if broadcast_type == BroadcastType.Row:
        return matrix[:1].expand(32, 32)
    if broadcast_type == BroadcastType.Column:
        return matrix[:, :1].expand(32, 32)
    return matrix[:1, :1].expand(32, 32)


@pytest.mark.parametrize(
    "broadcast_type",
    [BroadcastType.Row, BroadcastType.Column, BroadcastType.Scalar],
    ids=lambda b: b.name,
)
def test_a_broadcast_copy_repeats_one_row_column_or_datum(broadcast_type):
    values = torch.arange(TILE, dtype=torch.float32)
    golden = get_golden(
        DataCopySpec(DataCopyType.B2D, broadcast=broadcast_type), QUASAR
    )
    (image,) = golden.pack_stimuli([values], DataFormat.Float16_b)
    out = golden.run(image, DataFormat.Float16_b, DataFormat.Float16_b)
    matrix = _untilize(values.to(torch.bfloat16).float())
    expected = _tilize(_broadcast_matrix(matrix, broadcast_type))
    assert torch.equal(out.flatten().float(), expected)


@pytest.mark.parametrize(
    "num_faces_r_dim, sources", [(1, [0, 1]), (2, [0, 0])], ids=["16x32", "32x16"]
)
def test_a_row_broadcast_follows_the_face_grid(num_faces_r_dim, sources):
    """Two faces side by side keep their own row 0. Stacked, the lower face
    repeats the upper face's row 0."""
    values = torch.arange(2 * 256, dtype=torch.float32)
    golden = get_golden(
        DataCopySpec(DataCopyType.B2D, broadcast=BroadcastType.Row), QUASAR
    )
    (image,) = golden.pack_stimuli([values], DataFormat.Float16_b, num_faces=2)
    out = golden.run(
        image,
        DataFormat.Float16_b,
        DataFormat.Float16_b,
        num_faces=2,
        num_faces_r_dim=num_faces_r_dim,
    )
    faces = values.to(torch.bfloat16).float().reshape(2, 16, 16)
    expected = torch.stack([faces[s, 0].expand(16, 16) for s in sources])
    assert torch.equal(out.flatten().float(), expected.flatten())


def test_a_broadcast_unpacked_to_dest_keeps_every_bit():
    """Float32 goes to Dest whole and broadcasts there, so the low mantissa
    bits a src register would drop survive."""
    values = torch.arange(TILE, dtype=torch.float32) + 2**-20
    golden = get_golden(
        DataCopySpec(
            DataCopyType.B2D, unpack_to_dest=True, broadcast=BroadcastType.Scalar
        ),
        QUASAR,
    )
    (image,) = golden.pack_stimuli([values], DataFormat.Float32)
    out = golden.run(image, DataFormat.Float32, DataFormat.Float32, dest_acc=True)
    assert golden.last_chain.steps[0].name == "l1_to_dest(in0)"
    assert out.flatten().tolist() == [2**-20] * TILE


@pytest.mark.parametrize("acc_to_dest, expected", [(False, 3.0), (True, 5.0)])
def test_acc_to_dest_adds_the_second_operand_or_overwrites_with_it(
    acc_to_dest, expected
):
    golden = get_golden(
        DataCopySpec(
            DataCopyType.B2D,
            broadcast=BroadcastType.Scalar,
            acc_to_dest=acc_to_dest,
        ),
        QUASAR,
    )
    images = golden.pack_stimuli(
        [torch.full((TILE,), 2.0), torch.full((TILE,), 3.0)], DataFormat.Float16_b
    )
    out = golden.run(images, DataFormat.Float16_b, DataFormat.Float16_b)
    assert out.flatten().tolist() == [expected] * TILE


def test_acc_to_dest_refuses_a_copy_straight_to_dest():
    golden = get_golden(DataCopySpec(unpack_to_dest=True, acc_to_dest=True), QUASAR)
    images = golden.pack_stimuli([torch.ones(TILE)] * 2, DataFormat.Float32)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="acc_to_dest adds in the FPU"
    ):  # allow-pytest.raises: host-only test
        golden.run(images, DataFormat.Float32, DataFormat.Float32, dest_acc=True)


def test_an_eltwise_broadcast_reads_srcB_broadcast():
    """Only SrcB broadcasts, so A keeps every datum."""
    a = torch.arange(TILE, dtype=torch.float32)
    b = torch.arange(TILE, dtype=torch.float32) * 2
    golden = get_golden(
        EltwiseBinarySpec(
            MathOperation.Elwsub, MathFidelity.LoFi, broadcast=BroadcastType.Column
        ),
        QUASAR,
    )
    images = golden.pack_stimuli([a, b], DataFormat.Float32)
    out = golden.run(images, DataFormat.Float32, DataFormat.Float32, dest_acc=True)
    expected = a - _tilize(_broadcast_matrix(_untilize(b), BroadcastType.Column))
    assert torch.equal(out.flatten(), expected)


def test_a_second_operand_a_chain_never_reads_is_refused():
    """The single-tile path checks this the way run_l1 and the blocked path do."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="never reads"
    ):  # allow-pytest.raises: host-only test
        DataCopyGolden(arch=QUASAR).run(
            [torch.ones(TILE), torch.ones(TILE)],
            DataFormat.Float16_b,
            DataFormat.Float16_b,
        )


def test_fewer_formats_than_operands_is_refused():
    """zip would stop at the one format and copy only the first operand."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="2 operands need 2 input formats, got 1"
    ):  # allow-pytest.raises: host-only test
        DataCopyGolden(arch=QUASAR).run(
            [torch.ones(TILE), torch.ones(TILE)],
            [DataFormat.Float16_b],
            DataFormat.Float16_b,
        )


# ---------------------------------------------------------------------------
# ReduceGolden


def _reduce_data(pool_type):
    """A 32x32 matrix whose sums and maxima are exact in Float16_b.

    The sum data is sparse, so even the scalar total stays on the bf16 lattice,
    and its columns and rows sum to different values, so a misplaced pool shows.
    """
    rows = torch.arange(32).unsqueeze(1)
    cols = torch.arange(32).unsqueeze(0)
    if pool_type == ReducePool.Max:
        return ((rows * 5 + cols * 3) % 31 - 15).float()
    return torch.where(rows % 8 == 0, (cols % 4).float(), torch.zeros(32, 32))


def _reduced(matrix, reduce_dim, pool_type):
    """Where each reduce leaves its result in a 32x32 tile, zero elsewhere."""
    pool = (
        (lambda m, dim: m.amax(dim=dim))
        if pool_type == ReducePool.Max
        else (lambda m, dim: m.sum(dim=dim))
    )
    out = torch.zeros(32, 32)
    if reduce_dim == ReduceDimension.Column:
        out[0] = pool(matrix, 0)
    elif reduce_dim == ReduceDimension.Row:
        out[:, 0] = pool(matrix, 1)
    else:
        out[0, 0] = pool(matrix.flatten(), 0)
    return out


def _run_reduce(spec, data, **kwargs):
    golden = get_golden(spec, QUASAR)
    images = golden.pack_stimuli([data, torch.ones(TILE)], DataFormat.Float16_b)
    return golden.run(images, DataFormat.Float16_b, DataFormat.Float16_b, **kwargs)


@pytest.mark.parametrize("pool_type", [ReducePool.Sum, ReducePool.Max], ids=str)
@pytest.mark.parametrize(
    "reduce_dim",
    [ReduceDimension.Column, ReduceDimension.Row, ReduceDimension.Scalar],
    ids=str,
)
def test_a_reduce_packs_only_the_reduced_row_column_or_datum(reduce_dim, pool_type):
    """Each dimension pools to its own place, and the pack edge mask zeroes
    every datum the pool did not write."""
    matrix = _reduce_data(pool_type)
    out = _run_reduce(ReduceSpec(reduce_dim, pool_type), _tilize(matrix))
    expected = _reduced(matrix, reduce_dim, pool_type)
    assert torch.equal(_untilize(out.flatten()), expected)


@pytest.mark.parametrize("pool_type", [ReducePool.Sum, ReducePool.Max], ids=str)
def test_a_reduce_to_one_folds_every_tile_into_one_output(pool_type):
    """A FoldLayout of two keeps pooling the second tile into the first's Dest."""
    first = _reduce_data(pool_type)
    second = first.flip(0, 1)
    out = _run_reduce(
        ReduceSpec(ReduceDimension.Column, pool_type),
        torch.cat([_tilize(first), _tilize(second)]),
        layout=FoldLayout(2),
    )
    expected = _reduced(torch.cat([first, second]), ReduceDimension.Column, pool_type)
    assert torch.equal(_untilize(out.flatten()), expected)


def test_a_tilize_reduce_pools_each_tile_of_whole_rows():
    """Two tiles side by side in row-major L1 reduce into two outputs."""
    matrix = torch.cat(
        [_reduce_data(ReducePool.Sum), 2 * _reduce_data(ReducePool.Sum)], dim=1
    )
    out = _run_reduce(
        ReduceSpec(ReduceDimension.Column, ReducePool.Sum, tilize_ct_dim=2),
        matrix.flatten(),
    )
    tiles = out.flatten().float().reshape(2, TILE)
    for tile, half in zip(tiles, matrix.split(32, dim=1)):
        expected = _reduced(half, ReduceDimension.Column, ReducePool.Sum)
        assert torch.equal(_untilize(tile), expected)


def test_a_reduce_refuses_min():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="has no MIN"
    ):  # allow-pytest.raises: host-only test
        ReduceGolden(ReduceDimension.Column, ReducePool.Min, arch=QUASAR)


def test_a_reduce_refuses_a_scaler_of_more_than_one_tile():
    golden = get_golden(ReduceSpec(ReduceDimension.Column, ReducePool.Sum), QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="scaler operand holds 2 tiles"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [torch.ones(TILE), torch.ones(2 * TILE)],
            DataFormat.Float16_b,
            DataFormat.Float16_b,
        )


# ---------------------------------------------------------------------------
# L1 accumulation


def _copy_onto(held, value, out_format=DataFormat.Float16_b):
    """A copy of a tile of `value`, packed with L1 accumulation onto `held`."""
    golden = get_golden(DataCopySpec(DataCopyType.A2D), QUASAR)
    return golden.run(
        torch.full((TILE,), value),
        out_format,
        out_format,
        pack=PackEffects(l1_acc=L1Accumulation.Yes),
        l1_acc_onto=torch.full((TILE,), held),
    ).flatten()


def test_l1_acc_adds_the_pack_onto_what_l1_holds():
    assert _copy_onto(2.0, 1.0).tolist() == [3.0] * TILE


def test_l1_acc_rounds_the_sum_to_nearest_even_in_the_l1_format():
    """1 + 2^-7 + 2^-8 is a tie in Float16_b, so it rounds up to the even
    mantissa. Truncating would keep 1 + 2^-7."""
    out = _copy_onto(1.0 + 2**-7, 2**-8)
    assert out.float().tolist() == [1.0 + 2**-6] * TILE


def test_l1_acc_saturates_an_integer_sum():
    out = _copy_onto(100, 100, out_format=DataFormat.Int8)
    assert out.tolist() == [127] * TILE


@pytest.mark.parametrize(
    "l1_acc, onto",
    [(L1Accumulation.Yes, None), (L1Accumulation.No, torch.ones(TILE))],
    ids=["acc-without-l1", "l1-without-acc"],
)
def test_l1_acc_and_the_l1_it_adds_onto_come_together(l1_acc, onto):
    golden = get_golden(DataCopySpec(DataCopyType.A2D), QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="l1_acc_onto"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            torch.ones(TILE),
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            pack=PackEffects(l1_acc=l1_acc),
            l1_acc_onto=onto,
        )


# SFPU typecast


def _typecast(values, src, dst, dest_format, trace=None, model=SfpuModel.Granular):
    """`values` copied to Dest as `dest_format`, cast from `src` to `dst`, and
    packed to `dst`. Float16_b goes through SrcA, as its variants do."""
    direct = src != DataFormat.Float16_b
    golden = get_golden(SfpuSpec(Typecast(src, dst), unpack_to_dest=direct), QUASAR)
    return golden.run(
        values,
        src,
        dst,
        dest_acc=dest_format in (DataFormat.Float32, DataFormat.Int32),
        dest_format=dest_format,
        trace=trace,
        sfpu_model=model,
    ).flatten()


def _tile_repeating(values, dtype):
    """A tile of `values` repeated, and how many datums each covers."""
    return torch.tensor(values * (TILE // len(values) + 1), dtype=dtype)[:TILE]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_typecast_float32_to_uint16_clamps_rounds_to_even_and_saturates(model):
    """The cases test_eltwise_unary_sfpu_quasar.py pins on the device for this
    pair: a negative clamps to 0, a tie goes to even, and past the range
    saturates."""
    cases = [
        (-2.5, 0),
        (0.5, 0),
        (3.5, 4),
        (100.6, 101),
        (65535.5, 65535),
        (float("inf"), 65535),
        (float("-inf"), 0),
    ]
    out = _typecast(
        _tile_repeating([v for v, _ in cases], torch.float32),
        DataFormat.Float32,
        DataFormat.UInt16,
        DataFormat.Float32,
        model=model,
    )
    assert out.tolist() == _tile_repeating([w for _, w in cases], torch.int64).tolist()


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_typecast_to_int8_in_a_32_bit_dest_packs_from_an_int32_word(model):
    """The 8-bit result is stored as a whole Int32 word, which the packer then
    narrows. Int8 is sign-magnitude, so it saturates at -127."""
    out = _typecast(
        _tile_repeating([-200.0, 2.5, 127.4], torch.float32),
        DataFormat.Float32,
        DataFormat.Int8,
        DataFormat.Float32,
        model=model,
    )
    assert out[:3].tolist() == [-127, 2, 127]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_typecast_int32_to_float16_b_rounds_ties_to_even(model):
    out = _typecast(
        _tile_repeating([257, 259, -257], torch.int32),
        DataFormat.Int32,
        DataFormat.Float16_b,
        DataFormat.Int32,
        model=model,
    )
    assert out[:3].float().tolist() == [256.0, 260.0, -256.0]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_typecast_signed_to_unsigned_integer_clamps_negatives(model):
    out = _typecast(
        _tile_repeating([-5, 7, 127], torch.int8),
        DataFormat.Int8,
        DataFormat.UInt8,
        DataFormat.Int8,
        model=model,
    )
    assert out[:3].tolist() == [0, 7, 127]


@pytest.mark.parametrize(
    "src, dst, dest_format, values",
    [
        (
            DataFormat.Float32,
            DataFormat.Int32,
            DataFormat.Float32,
            [-1.0e9, 32767.5, -2.5, 0.49, 100000.5, float("inf")],
        ),
        (
            DataFormat.Float16_b,
            DataFormat.UInt8,
            DataFormat.Float16_b,
            [-3.0, 0.5, 254.5, 300.0],
        ),
        (DataFormat.Int32, DataFormat.UInt16, DataFormat.Int32, [-5, 0, 65535]),
        (DataFormat.UInt16, DataFormat.UInt8, DataFormat.UInt16, [0, 255, 256, 65535]),
        (DataFormat.Int8, DataFormat.Float16_b, DataFormat.Int8, [-127, 3, 0]),
        (DataFormat.Int16, DataFormat.Int32, DataFormat.Int16, [-32767, 5]),
    ],
)
def test_typecast_models_agree(src, dst, dest_format, values):
    """One case per branch of the kernel: the instruction model and the
    simplified one give the same bytes."""
    dtype = (
        torch.float32
        if src in (DataFormat.Float32, DataFormat.Float16_b)
        else torch.int64
    )
    tile = _tile_repeating(values, dtype)
    granular, simplified = (
        _typecast(tile, src, dst, dest_format, model=model) for model in SfpuModel
    )
    assert torch.equal(granular, simplified)


@pytest.mark.parametrize(
    "src, dst, runs",
    [
        (DataFormat.Float16_b, DataFormat.Float32, False),
        (DataFormat.Float32, DataFormat.Float16_b, False),
        (DataFormat.Int32, DataFormat.Float32, True),
    ],
)
def test_typecast_skips_the_sfpu_where_the_kernel_does(src, dst, runs):
    """is_unary_sfpu_no_op copies the two float widenings and narrowings
    without an SFPU pass, and the packer converts."""
    trace = []
    dest_format = DataFormat.Int32 if src == DataFormat.Int32 else DataFormat.Float32
    _typecast(torch.ones(TILE), src, dst, dest_format, trace=trace)
    assert any(r.name.startswith("typecast(") for r in trace) == runs


@pytest.mark.parametrize(
    "dst, dest_format, after",
    [
        (DataFormat.Float16_b, DataFormat.Float32, DataFormat.Float32),
        (DataFormat.Float16_b, DataFormat.Int32, DataFormat.Float32),
        (DataFormat.Int8, DataFormat.Float32, DataFormat.Int32),
        (DataFormat.UInt8, DataFormat.Int32, DataFormat.Int32),
        (DataFormat.Int8, DataFormat.Float16_b, DataFormat.Int8),
        (DataFormat.Int16, DataFormat.Float32, DataFormat.Int16),
        (DataFormat.UInt16, DataFormat.Float16_b, DataFormat.UInt16),
    ],
)
def test_typecast_says_what_dest_holds_for_the_pack(dst, dest_format, after):
    src = DataFormat.Int32 if dst == DataFormat.Float16_b else DataFormat.Float32
    assert Typecast(src, dst).dest_format_after(dest_format) == after


def test_typecast_refuses_float16():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not modelled"
    ):  # allow-pytest.raises: host-only test
        Typecast(DataFormat.Float16, DataFormat.Float32)


# SFPU fill


def _fill(fill, dest_format, model=SfpuModel.Granular):
    """A tile of ones unpacked to Dest as `dest_format`, filled, and packed
    in that format."""
    dtype = format_dict[dest_format]
    golden = get_golden(SfpuSpec(fill), QUASAR)
    return golden.run(
        torch.ones(TILE, dtype=dtype),
        dest_format,
        dest_format,
        dest_acc=dest_format in (DataFormat.Float32, DataFormat.Int32),
        dest_format=dest_format,
        sfpu_model=model,
    ).flatten()


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "dest_format, expected",
    [
        (DataFormat.Float32, 1.0 + 2**-20),
        (DataFormat.Float16_b, 1.0),
    ],
)
def test_float_fill_stores_in_the_format_dest_holds(model, dest_format, expected):
    """The store takes its format from Dest, so a Float16_b Dest keeps the top
    16 bits of the value."""
    out = _fill(Fill(1.0 + 2**-20), dest_format, model)
    assert torch.equal(out.float(), torch.full((TILE,), expected))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "fmt, value",
    [
        (DataFormat.Int32, -(2**31) + 1),
        (DataFormat.Int16, 32767),
        (DataFormat.Int8, 127),
        (DataFormat.UInt8, 255),
    ],
)
def test_integer_fill_stores_the_value(model, fmt, value):
    out = _fill(Fill(value, fmt), fmt, model)
    assert out.tolist() == [value] * TILE


def test_integer_fill_below_int32_loads_only_the_low_16_bits():
    """-5 loads as 0xFFFB with no sign, so INT8 stores its low 7 bits, 123.
    The simplified model refuses it rather than giving -5."""
    fill = Fill(-5, DataFormat.Int8)
    assert _fill(fill, DataFormat.Int8)[0] == 123
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Simplified"
    ):  # allow-pytest.raises: host-only test
        _fill(fill, DataFormat.Int8, SfpuModel.Simplified)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_float_fill_of_an_integer_dest_is_refused(model):
    """Mode SRCB would store the float into the integer format Dest holds."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="float fill of a"
    ):  # allow-pytest.raises: host-only test
        _fill(Fill(5.0), DataFormat.Int32, model)


@pytest.mark.parametrize(
    "fmt, dest_format",
    [(DataFormat.Int32, DataFormat.Int16), (DataFormat.Int8, DataFormat.Int32)],
)
def test_integer_fill_of_a_dest_of_another_width_is_refused(fmt, dest_format):
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not modelled"
    ):  # allow-pytest.raises: host-only test
        Fill(5, fmt).dest_format_after(dest_format)


def test_integer_fill_takes_an_int():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="takes an int"
    ):  # allow-pytest.raises: host-only test
        Fill(5.0, DataFormat.Int32)


# SFPU square


def _square(values, dest_format, model=SfpuModel.Granular, out=None):
    """`values` unpacked to Dest as `dest_format`, squared and packed."""
    golden = get_golden(SfpuSpec(Square()), QUASAR)
    return golden.run(
        values,
        dest_format,
        out or dest_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        sfpu_model=model,
    ).flatten()


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_square_into_a_float16_b_dest_truncates(model):
    """1 + 2**-7 squared is 1 + 2**-6 + 2**-14, which the BF16 store cuts to
    1 + 2**-6 where rounding would give the same, and 1 + 3 * 2**-7 squared
    is 1 + 6 * 2**-7 + 9 * 2**-14, which it cuts to 1 + 6 * 2**-7."""
    tile = _tile_repeating([1 + 2**-7, 1 + 3 * 2**-7], torch.bfloat16)
    out = _square(tile, DataFormat.Float16_b, model)
    assert out[:2].float().tolist() == [1 + 2**-6, 1 + 6 * 2**-7]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_square_rounds_in_a_float32_dest_and_flushes_what_underflows(model):
    """The product rounds once to nearest even. Below 2**-63 the square falls
    below the normal range, so it is 0, as it is of a denormal input. 2**-63
    squares to 2**-126, the smallest normal."""
    values = [1 + 2**-12, 2.0**-64, 1.5 * 2.0**-64, 2.0**-63, 1e-40, -3.0]
    out = _square(_tile_repeating(values, torch.float32), DataFormat.Float32, model)
    expected = [1 + 2**-11, 0.0, 0.0, 2.0**-126, 0.0, 9.0]
    assert out[: len(values)].tolist() == expected


def test_square_models_agree_on_random_tiles():
    torch.manual_seed(3)
    for dest_format, dtype in (
        (DataFormat.Float32, torch.float32),
        (DataFormat.Float16_b, torch.bfloat16),
    ):
        x = torch.randn(TILE, dtype=torch.float64) * torch.pow(
            2.0, torch.randint(-70, 64, (TILE,)).double()
        )
        tile = x.to(dtype)
        granular, simplified = (_square(tile, dest_format, m) for m in SfpuModel)
        assert torch.equal(granular.float(), simplified.float())


def test_square_of_an_integer_dest_is_refused():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="SRCB"
    ):  # allow-pytest.raises: host-only test
        _square(torch.ones(TILE, dtype=torch.int32), DataFormat.Int32)


@pytest.mark.parametrize("arch", [WORMHOLE, BLACKHOLE], ids=lambda a: a.name)
def test_sfpu_golden_is_quasar_only(arch):
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Sfpu is modelled for Quasar"
    ):  # allow-pytest.raises: host-only test
        get_golden(SfpuSpec(Typecast(DataFormat.Int32, DataFormat.Float32)), arch)


@pytest.mark.parametrize("direct", [True, False], ids=["unpack_to_dest", "a2d"])
def test_sfpu_golden_copies_into_dest_runs_the_op_and_packs(direct):
    trace = []
    src, dst = (
        (DataFormat.Int32, DataFormat.Float32)
        if direct
        else (DataFormat.Float16_b, DataFormat.UInt16)
    )
    _typecast(torch.ones(TILE), src, dst, src, trace=trace)
    copy = ["l1_to_dest(in0)"] if direct else ["l1_to_srcA(in0)", "datacopy"]
    assert [r.name for r in trace] == copy + ["typecast(dest)", "dest_to_l1(out)"]


def _binop_scalar(mathop, value_bits, values, dest_format, model):
    """`values` unpacked to Dest as `dest_format`, x op s, and packed."""
    golden = get_golden(SfpuSpec(BinopWithScalar(mathop, value_bits)), QUASAR)
    return golden.run(
        values,
        dest_format,
        dest_format,
        dest_acc=dest_format.is_32_bit(),
        dest_format=dest_format,
        sfpu_model=model,
    ).flatten()


_FP32_TWO, _FP32_HALF = 0x40000000, 0x3F000000


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "mathop, bits, expected",
    [
        (MathOperation.ScalarAdd, _FP32_TWO, [3 + 2**-7, 1.0]),
        (MathOperation.ScalarSub, _FP32_TWO, [-1 + 2**-7, -3.0]),
        (MathOperation.ScalarMul, _FP32_TWO, [2 + 2**-6, -2.0]),
        (MathOperation.ScalarDiv, _FP32_HALF, [0.5 + 2**-8, -0.5]),
        (MathOperation.ScalarRsub, _FP32_TWO, [1 - 2**-7, 3.0]),
    ],
)
def test_binop_with_scalar_on_a_float32_dest(model, mathop, bits, expected):
    """DIV is given 1 / divisor and multiplies."""
    tile = _tile_repeating([1 + 2**-7, -1.0], torch.float32)
    out = _binop_scalar(mathop, bits, tile, DataFormat.Float32, model)
    assert out[:2].tolist() == expected


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_binop_with_scalar_rsub_rounds_into_a_float16_b_dest_and_add_truncates(model):
    """2 - (1 + 2**-7) is 1 - 2**-7 exactly, but 2 - 2**-9 needs rounding:
    RSUB rounds it to 2.0, where ADD's store of -2**-9 + 2 truncates."""
    tile = _tile_repeating([2.0**-9], torch.bfloat16)
    rsub = _binop_scalar(
        MathOperation.ScalarRsub, _FP32_TWO, -tile, DataFormat.Float16_b, model
    )
    add = _binop_scalar(
        MathOperation.ScalarAdd, _FP32_TWO, -tile, DataFormat.Float16_b, model
    )
    assert rsub[0].item() == 2.0
    assert add[0].item() == 2.0 - 2**-7


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_binop_with_scalar_on_int32_wraps(model):
    tile = _tile_repeating([2**31 - 2, -(2**31) + 1, 7], torch.int32)
    add = _binop_scalar(MathOperation.AddInt32, 5, tile, DataFormat.Int32, model)
    sub = _binop_scalar(MathOperation.SubInt32, 5, tile, DataFormat.Int32, model)
    assert add[:3].tolist() == [-(2**31) + 3, -(2**31) + 6, 12]
    assert sub[:3].tolist() == [2**31 - 7, 2**31 - 4, 2]


@pytest.mark.parametrize(
    "mathop, bits",
    [(MathOperation.ScalarAdd, 0x3EAAAAAB), (MathOperation.AddInt32, 5000)],
    ids=["not_bf16", "not_imm12"],
)
def test_binop_with_scalar_the_compiler_cannot_fold_is_refused_by_granular(
    mathop, bits
):
    fmt = DataFormat.Int32 if mathop == MathOperation.AddInt32 else DataFormat.Float32
    tile = torch.ones(TILE, dtype=format_dict[fmt])
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Simplified"
    ):  # allow-pytest.raises: host-only test
        _binop_scalar(mathop, bits, tile, fmt, SfpuModel.Granular)
    _binop_scalar(mathop, bits, tile, fmt, SfpuModel.Simplified)


def _where(operands, fmt, model, vector_mode=VectorMode.RC, out_tile=0, **kwargs):
    """`operands` unpacked to Dest tiles 0, 1 and 2, where, and the out tile packed."""
    golden = get_golden(SfpuSpec(Where(vector_mode, out_tile)), QUASAR)
    return golden.run(
        list(operands),
        fmt,
        fmt,
        dest_acc=fmt.is_32_bit(),
        dest_format=fmt,
        sfpu_model=model,
        **kwargs,
    ).flatten()


_FACE = TILE // 4


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
def test_where_takes_in1_where_the_condition_is_not_zero(fmt, model):
    """A -0.0 condition in Dest is not zero as a word, so it takes in1."""
    dtype = format_dict[fmt]
    cond = _tile_repeating([0.0, 1.0, -0.0, -3.0], dtype)
    true_val = torch.full((TILE,), 2.0, dtype=dtype)
    false_val = torch.full((TILE,), 11.0, dtype=dtype)
    out = Where().apply(
        QUASAR.blocks(), (cond, true_val, false_val), fmt, Geometry(), model
    )
    assert out[:4].tolist() == [11.0, 2.0, 2.0, 2.0]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "vector_mode, faces",
    [
        (VectorMode.None_, [0]),
        (VectorMode.R, [0, 1]),
        (VectorMode.C, [0, 2]),
        (VectorMode.RC, [0, 1, 2, 3]),
    ],
)
@pytest.mark.parametrize("out_tile", [0, 3])
def test_where_runs_the_vector_mode_faces_and_leaves_the_rest(
    vector_mode, faces, out_tile, model
):
    """Faces outside the vector mode keep the condition when the result goes
    over it, and the zeros of a cleared Dest when it goes past the operands."""
    cond = torch.full((TILE,), 5.0)
    true_val = torch.full((TILE,), 2.0)
    false_val = torch.full((TILE,), 11.0)
    out = _where(
        (cond, true_val, false_val),
        DataFormat.Float32,
        model,
        vector_mode=vector_mode,
        out_tile=out_tile,
    )
    kept = 5.0 if out_tile == 0 else 0.0
    for face in range(4):
        expected = 2.0 if face in faces else kept
        assert torch.all(out[face * _FACE : (face + 1) * _FACE] == expected)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_where_on_int32_keeps_every_word(model):
    """-2**31 is not zero, and lands unchanged from L1 through Dest and back
    when L1 holds two's complement words."""
    cond = _tile_repeating([0, -(2**31), 1], torch.int32)
    true_val = _tile_repeating([-(2**31), 7, 2**31 - 1], torch.int32)
    false_val = _tile_repeating([-5, 9, 0], torch.int32)
    out = _where(
        (cond, true_val, false_val), DataFormat.Int32, model, twos_complement=True
    )
    assert out[:3].tolist() == [-5, 7, 2**31 - 1]
    assert torch.equal(out, torch.where(cond != 0, true_val, false_val))


def test_where_steps_run_per_result_tile():
    trace = []
    operands = [torch.zeros(2 * TILE)] * 3
    _where(operands, DataFormat.Float32, SfpuModel.Granular, out_tile=3, trace=trace)
    names = [record.name for record in trace]
    assert names[:5] == [
        "l1_to_dest(in0)",
        "l1_to_dest(in1)",
        "l1_to_dest(in2)",
        "where(dest_t3)",
        "dest_to_l1(out)",
    ]
    assert len(names) == 10


def test_where_is_refused_on_a_16_row_tile():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="32x32"
    ):  # allow-pytest.raises: host-only test
        _where(
            [torch.zeros(TILE // 2)] * 3,
            DataFormat.Float32,
            SfpuModel.Granular,
            num_faces=2,
        )


def _ternary(op, operands, fmt, model):
    """`operands` unpacked to Dest tiles 0, 1 and 2, `op`, and tile 0 packed."""
    return (
        get_golden(SfpuSpec(op), QUASAR)
        .run(
            list(operands),
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=fmt,
            sfpu_model=model,
        )
        .flatten()
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_lerp_and_mac_fuse_into_one_rounding_on_a_float32_dest(model):
    """(1 + 2**-12) squared is 1 + 2**-11 + 2**-24, whose last term a
    separate fp32 rounding of the product would lose before the -1."""
    a = torch.full((TILE,), 1 + 2.0**-12)
    mac = _ternary(Mac(), (a, a, torch.full((TILE,), -1.0)), DataFormat.Float32, model)
    assert mac[0].item() == 2.0**-11 + 2.0**-24
    start = torch.full((TILE,), 1.0)
    end = torch.full((TILE,), 3.0)
    weight = torch.full((TILE,), 0.25)
    lerp = _ternary(Lerp(), (start, end, weight), DataFormat.Float32, model)
    assert lerp[0].item() == 1.5


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize("op", [Lerp(), Mac()], ids=["lerp", "mac"])
def test_lerp_and_mac_round_to_nearest_even_into_a_float16_b_dest(op, model):
    """1 + 2**-7 + 2**-8 is a bf16 tie above 1 + 2**-7, whose last bit is
    odd, so it rounds up where a store would truncate it down."""
    tie = 1 + 2.0**-7 + 2.0**-8
    if isinstance(op, Mac):
        operands = (torch.ones(TILE), torch.ones(TILE), torch.full((TILE,), tie - 1))
    else:
        operands = (torch.zeros(TILE), torch.ones(TILE), torch.full((TILE,), tie))
    operands = [x.to(torch.bfloat16) for x in operands]
    out = _ternary(op, operands, DataFormat.Float16_b, model)
    assert out[0].item() == 1 + 2.0**-6


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize("op", [Lerp(), Mac()], ids=["lerp", "mac"])
def test_lerp_and_mac_models_agree(op, fmt):
    generator = torch.Generator().manual_seed(7)
    operands = [
        (torch.rand(2 * TILE, generator=generator) * 16 - 8).to(format_dict[fmt])
        for _ in range(3)
    ]
    granular = _ternary(op, operands, fmt, SfpuModel.Granular)
    simplified = _ternary(op, operands, fmt, SfpuModel.Simplified)
    assert torch.equal(granular, simplified)


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize(
    "op, operands, expected",
    [
        # 1 + 2 * 3 * 0.5
        (Addcmul(2.0), (1.0, 3.0, 0.5), 4.0),
        # 1 + 2 * 3 / 0.5
        (Addcdiv(2.0), (1.0, 3.0, 0.5), 13.0),
        # 0.5 + sin(pi * 0.5)**2 / 2, whose sine is 1 to within fp32
        (SnakeBeta(), (0.5, torch.pi, 2.0), 1.0),
    ],
    ids=["addcmul", "addcdiv", "snake_beta"],
)
def test_addcmul_addcdiv_and_snake_beta_compute_their_formulas(
    op, operands, expected, fmt
):
    operands = [torch.full((TILE,), x).to(format_dict[fmt]) for x in operands]
    out = _ternary(op, operands, fmt, SfpuModel.Granular)
    assert torch.all(out == expected)


def test_addcmul_rounds_to_nearest_even_into_a_float16_b_dest():
    """1 + 2 * 3 * 2**-9 is the bf16 tie 1 + 2**-7 + 2**-8 above an odd last
    bit, so it rounds up where a store would truncate it down."""
    operands = [
        torch.full((TILE,), x, dtype=torch.bfloat16) for x in (1.0, 3 * 2.0**-9, 1.0)
    ]
    out = _ternary(Addcmul(2.0), operands, DataFormat.Float16_b, SfpuModel.Granular)
    assert out[0].item() == 1 + 2.0**-6


def test_addcdiv_is_refused_on_an_integer_dest():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="addcdiv on a Int32 Dest"
    ):  # allow-pytest.raises: host-only test
        Addcdiv(2.0).apply(None, [], DataFormat.Int32, None)


def _reduce(op, values, fmt, model):
    """`values`, tiles in Dest order, reduced in a Dest of `fmt`, and packed."""
    return (
        get_golden(SfpuSpec(op), QUASAR)
        .run(
            values,
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=fmt,
            sfpu_model=model,
            twos_complement=fmt == DataFormat.Int32,
        )
        .flatten()
    )


def _column_tile(column_values, fmt):
    """One tile whose column 0 holds `column_values` from row 0 down, in Dest
    order: rows 0 to 15 in face 0, the rest in face 2."""
    tile = torch.zeros(4, 16, 16, dtype=torch.float64)
    values = torch.tensor(column_values, dtype=torch.float64)
    tile[0, : min(16, len(values)), 0] = values[:16]
    tile[2, : max(0, len(values) - 16), 0] = values[16:]
    return tile.flatten().to(format_dict[fmt])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_sfpu_reduce_column_truncates_into_a_float16_b_dest(model):
    """1 + 1.5 * 2**-8 is closer to 1 + 2**-7, but the store truncates."""
    op = SfpuReduce(ReduceDimension.Column, ReducePool.Sum)
    tile = _column_tile([1.0, 1.5 * 2.0**-8], DataFormat.Float16_b)
    out = _reduce(op, tile, DataFormat.Float16_b, model)
    assert out[0].item() == 1.0


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_sfpu_reduce_column_sum_folds_in_the_kernel_order(model):
    """1.0 then 31 times 2**-24. Added from row 0 down, each 2**-24 is a tie
    that rounds back to 1.0. The kernel folds rows 0, 4, 8 and 12 first, and
    1 + 3 * 2**-24 rounds up to 1 + 4 * 2**-24, after which every add is
    exact: 1 + 32 * 2**-24."""
    op = SfpuReduce(ReduceDimension.Column, ReducePool.Sum)
    column = [1.0] + [2.0**-24] * 31
    out = _reduce(
        op, _column_tile(column, DataFormat.Float32), DataFormat.Float32, model
    )
    assert out[0].item() == 1.0 + 2.0**-19


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize("row, expected", [(0, None), (5, 31.0), (31, 30.0)])
def test_sfpu_reduce_max_keeps_a_nan_only_from_the_first_row(model, row, expected):
    """SFPSWAP never moves a NaN, so the fold keeps one already in its
    destination, and one that arrives drops out with everything folded into
    its register. Row 31 is the last of rows 19, 23, 27 and 31, so its NaN
    takes the 31 with it."""
    op = SfpuReduce(ReduceDimension.Column, ReducePool.Max)
    column = [float(r) for r in range(32)]
    column[row] = float("nan")
    out = _reduce(
        op, _column_tile(column, DataFormat.Float32), DataFormat.Float32, model
    )
    if expected is None:
        assert math.isnan(out[0].item())
    else:
        assert out[0].item() == expected


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "column, expected",
    [([-33] + [0] * 31, -1), ([33] + [0] * 31, 1), ([-(2**31)] + [0] * 31, -(2**26))],
    ids=["negative", "positive", "int32_min"],
)
def test_sfpu_reduce_int32_column_average_truncates_toward_zero(
    model, column, expected
):
    op = SfpuReduce(ReduceDimension.Column, ReducePool.Average)
    out = _reduce(op, _column_tile(column, DataFormat.Int32), DataFormat.Int32, model)
    assert out[0].item() == expected


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_sfpu_reduce_int32_sum_wraps(model):
    op = SfpuReduce(ReduceDimension.Column, ReducePool.Sum)
    column = [2**31 - 1, 1] + [0] * 30
    out = _reduce(op, _column_tile(column, DataFormat.Int32), DataFormat.Int32, model)
    assert out[0].item() == -(2**31)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_sfpu_reduce_row_average_spans_the_block(model):
    """Three tiles across: each row's 96 values sum on, times the fp32 of
    1/96, into column 0 of the row's first tile."""
    op = SfpuReduce(ReduceDimension.Row, ReducePool.Average, block_ct_dim=3)
    tiles = torch.ones(3 * TILE)
    out = _reduce(op, tiles, DataFormat.Float32, model)
    recip = torch.tensor(1 / 96, dtype=torch.float32).item()
    expected = torch.tensor(96 * recip, dtype=torch.float32).item()
    assert out[0].item() == expected


def test_sfpu_reduce_row_block_has_to_fit_dest():
    op = SfpuReduce(ReduceDimension.Row, ReducePool.Sum, block_ct_dim=5)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="does not fit"
    ):
        _reduce(op, torch.ones(5 * TILE), DataFormat.Float32, SfpuModel.Granular)


@pytest.mark.parametrize(
    "fmt", [DataFormat.Float32, DataFormat.Float16_b, DataFormat.Int32]
)
@pytest.mark.parametrize("pool", list(ReducePool), ids=lambda p: p.name)
@pytest.mark.parametrize(
    "dim, block_ct_dim, tiles",
    [(ReduceDimension.Column, 1, 6), (ReduceDimension.Row, 2, 4)],
    ids=["column", "row"],
)
def test_sfpu_reduce_models_agree(dim, block_ct_dim, tiles, pool, fmt):
    """On every datum of every tile, the partial results beside the answer
    included."""
    if (
        fmt == DataFormat.Int32
        and pool == ReducePool.Average
        and dim == ReduceDimension.Row
    ):
        pytest.skip("the kernel has no Int32 row AVG")
    generator = torch.Generator().manual_seed(3)
    if fmt == DataFormat.Int32:
        values = torch.randint(-1000, 1000, (tiles * TILE,), generator=generator).to(
            torch.int32
        )
    else:
        values = (torch.rand(tiles * TILE, generator=generator) * 200 - 100).to(
            format_dict[fmt]
        )
        values[7] = float("nan")
    op = SfpuReduce(dim, pool, block_ct_dim)
    granular = _reduce(op, values, fmt, SfpuModel.Granular).to(torch.float64)
    simplified = _reduce(op, values, fmt, SfpuModel.Simplified).to(torch.float64)
    assert torch.equal(granular.isnan(), simplified.isnan())
    keep = ~granular.isnan()
    assert torch.equal(granular[keep], simplified[keep])


def _dest_tile(rows, layout):
    """A [32, 32] tile as Dest holds it in `layout`."""
    if layout == DataLayout.ROW_MAJOR:
        return rows.flatten()
    return rows.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).flatten()


def _tile_row0(tile, layout):
    """Tile row 0 of a Dest tile in `layout`."""
    if layout == DataLayout.ROW_MAJOR:
        return tile[:32]
    faces = tile.reshape(4, 16, 16)
    return torch.cat([faces[0, 0], faces[1, 0]])


def _max_pool(op, tiles, fmt, model):
    """Dest tiles `tiles` after the max pool in a Dest of `fmt`, one per row."""
    return (
        get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR)
        .run(
            torch.cat(tiles).to(format_dict[fmt]),
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=fmt,
            sfpu_model=model,
        )
        .reshape(len(tiles), -1)
        .to(torch.float64)
    )


def _row_codes():
    """Each tile row's index: its row number, in every column."""
    return torch.arange(32, dtype=torch.float64).reshape(32, 1).expand(32, 32)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "layout, num_rows, tied, winner",
    [
        (DataLayout.TILE, 9, (1, 2), 1),
        (DataLayout.ROW_MAJOR, 9, (1, 2), 2),
        (DataLayout.ROW_MAJOR, 32, (0, 31), 31),
    ],
    ids=["tile", "row_major", "row_major_32"],
)
def test_sfpu_max_pool_tie_goes_the_networks_way(model, layout, num_rows, tied, winner):
    """The TILE network keeps the lower row of a tie. The ROW_MAJOR one folds
    the even rows of each 8 before the odd, and a later 8 rows before an
    earlier."""
    rows = torch.zeros(32, 32, dtype=torch.float64)
    rows[list(tied)] = 5.0
    op = SfpuMaxPoolWithIndices(0, 1, layout, num_rows)
    tiles = [_dest_tile(rows, layout), _dest_tile(_row_codes(), layout)]
    out = _max_pool(op, tiles, DataFormat.Float32, model)
    assert torch.equal(_tile_row0(out[0], layout), torch.full((32,), 5.0))
    assert torch.equal(_tile_row0(out[1], layout), torch.full((32,), float(winner)))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "chunk, running, expected",
    [(0, 9.0, (2.0, 7.0)), (1, 9.0, (9.0, -1.0)), (1, 2.0, (2.0, 7.0))],
    ids=["seeds", "folds", "tie_keeps_the_current_chunk"],
)
def test_sfpu_max_pool_accumulates_into_the_tiles_above(
    model, chunk, running, expected
):
    """Chunk 0 overwrites the running result. A later chunk folds into it, and
    keeps its own index on a tie."""
    layout = DataLayout.ROW_MAJOR
    rows = torch.zeros(32, 32, dtype=torch.float64)
    rows[7] = 2.0
    running_rows = torch.full((32, 32), running, dtype=torch.float64)
    op = SfpuMaxPoolWithIndices(0, 2, layout, 32, accumulate=True, chunk=chunk)
    tiles = [
        _dest_tile(rows, layout),
        _dest_tile(running_rows, layout),
        _dest_tile(_row_codes(), layout),
        _dest_tile(torch.full((32, 32), -1.0, dtype=torch.float64), layout),
    ]
    out = _max_pool(op, tiles, DataFormat.Float16_b, model)
    for values, indices in ((0, 2), (1, 3)):
        assert torch.equal(
            _tile_row0(out[values], layout), torch.full((32,), expected[0])
        )
        assert torch.equal(
            _tile_row0(out[indices], layout), torch.full((32,), expected[1])
        )


@pytest.mark.parametrize(
    "layout, num_rows, accumulate, match",
    [
        (DataLayout.TILE, 32, False, "ROW_MAJOR"),
        (DataLayout.ROW_MAJOR, 9, True, "accumulates"),
    ],
)
def test_sfpu_max_pool_refuses_a_network_the_kernel_lacks(
    layout, num_rows, accumulate, match
):
    with pytest.raises(ValueError, match=match):  # allow-pytest.raises: host-only test
        SfpuMaxPoolWithIndices(0, 2, layout, num_rows, accumulate)


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize(
    "layout, num_rows, accumulate, chunk",
    [
        (DataLayout.TILE, 9, False, 0),
        (DataLayout.ROW_MAJOR, 9, False, 0),
        (DataLayout.ROW_MAJOR, 32, False, 0),
        (DataLayout.ROW_MAJOR, 32, True, 0),
        (DataLayout.ROW_MAJOR, 32, True, 1),
    ],
    ids=["tile", "row_major", "row_major_32", "acc_seed", "acc_fold"],
)
def test_sfpu_max_pool_models_agree(layout, num_rows, accumulate, chunk, fmt):
    """On row 0 of every tile, with ties, NaNs and denormals among the values.
    Simplified leaves the kernel's scratch rows alone, so only row 0 counts."""
    generator = torch.Generator().manual_seed(5)
    rows = torch.randint(-4, 4, (32, 32), generator=generator).to(torch.float64)
    rows[3, ::5] = float("nan")
    rows[6, 1::7] = 2.0**-130
    tiles = [_dest_tile(rows, layout), _dest_tile(-rows.flip(0), layout)]
    tiles += [_dest_tile(_row_codes(), layout), _dest_tile(-_row_codes(), layout)]
    op = SfpuMaxPoolWithIndices(0, 2, layout, num_rows, accumulate, chunk)
    granular = _max_pool(op, tiles, fmt, SfpuModel.Granular)
    simplified = _max_pool(op, tiles, fmt, SfpuModel.Simplified)
    for tile in range(4):
        g = _tile_row0(granular[tile], layout)
        s = _tile_row0(simplified[tile], layout)
        assert torch.equal(g.isnan(), s.isnan())
        assert torch.equal(g[~g.isnan()], s[~s.isnan()])


def _swiglu(gate, up, fmt, model):
    """Gate and up unpacked to Dest tiles 0 and 1, swiglu, and tile 2 packed."""
    return (
        get_golden(SfpuSpec(Swiglu()), QUASAR)
        .run(
            [gate, up],
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=fmt,
            sfpu_model=model,
        )
        .flatten()
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_swiglu_clamps_gate_above_and_up_on_both_sides(model):
    """A gate past 7 acts as 7, so the result is (clip(up) + 1) * 7 *
    sigmoid(1.702 * 7). Up is clipped to -7 below as well, and up = -1 gives
    exactly zero."""
    gate = torch.full((TILE,), 7.0)
    gate[1::2] = float("inf")
    up = torch.full((TILE,), 50.0)
    up[2] = -float("inf")
    up[3] = -1.0
    out = _swiglu(gate, up, DataFormat.Float32, model)
    sigmoid = 1 / (1 + math.exp(-1.702 * 7))
    assert out[0].item() == out[1].item() == pytest.approx(56 * sigmoid, rel=1e-6)
    assert out[2].item() == pytest.approx(-42 * sigmoid, rel=1e-6)
    assert out[3].item() == 0.0


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_swiglu_gate_takes_two_roundings_through_the_clamp(model):
    """The gate comes back as 7 - (7 - gate) in fp32, so one below half an
    ulp of 7 is lost and the result is zero."""
    up = torch.ones(TILE)
    out = _swiglu(torch.full((TILE,), 2.0**-24), up, DataFormat.Float32, model)
    assert out[0].item() == 0.0
    out = _swiglu(torch.full((TILE,), 2.0**-20), up, DataFormat.Float32, model)
    assert out[0].item() == pytest.approx(2.0**-20, rel=1e-3)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_swiglu_truncates_into_a_float16_b_dest(model):
    """The result is stored with no rounding, so the bf16 keeps the top 16
    bits of the fp32."""
    gate = torch.full((TILE,), 1.5).to(torch.bfloat16)
    up = torch.full((TILE,), 0.25).to(torch.bfloat16)
    wide = _swiglu(gate, up, DataFormat.Float32, model)[0]
    narrow = _swiglu(gate, up, DataFormat.Float16_b, model)[0]
    bits = wide.view(torch.int32) & ~0xFFFF
    assert narrow.to(torch.float32).item() == bits.view(torch.float32).item()


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
def test_swiglu_models_agree(fmt):
    generator = torch.Generator().manual_seed(11)
    gate, up = (
        (torch.rand(TILE, generator=generator) * 20 - 10).to(format_dict[fmt])
        for _ in range(2)
    )
    special = torch.tensor([float("inf"), -float("inf"), float("nan"), 0.0, -0.0])
    gate[: special.numel()] = special.to(gate.dtype)
    up[5 : 5 + special.numel()] = special.to(up.dtype)
    granular = _swiglu(gate, up, fmt, SfpuModel.Granular)
    simplified = _swiglu(gate, up, fmt, SfpuModel.Simplified)
    assert torch.equal(granular.isnan(), simplified.isnan())
    keep = ~granular.isnan()
    assert torch.equal(granular[keep], simplified[keep])


def _binary_sfpu(op, operands, fmt, model, out=None, dest_format=None, **kwargs):
    """`operands` unpacked to Dest tiles 0 to n - 1, `op`, and its out tile packed."""
    dest_format = dest_format or fmt
    return (
        get_golden(SfpuSpec(op), QUASAR)
        .run(
            list(operands),
            fmt,
            out or fmt,
            dest_acc=dest_format.is_32_bit(),
            dest_format=dest_format,
            sfpu_model=model,
            **kwargs,
        )
        .flatten()
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_nextafter_steps_one_fp32_word_and_flushes_a_subnormal_result(model):
    """1 toward 2 is 1 + 2**-23 and toward 0 is 1 - 2**-24. The smallest
    normal toward 0 is a subnormal, stored as a zero of its sign."""
    tiny = torch.finfo(torch.float32).tiny
    a = torch.tensor([1.0, 1.0, -tiny, 3.0] * (TILE // 4))
    b = torch.tensor([2.0, 0.0, 0.0, 3.0] * (TILE // 4))
    out = _binary_sfpu(
        BinarySfpu(MathOperation.SfpuNextafter), [a, b], DataFormat.Float32, model
    )
    assert out[:4].tolist() == [1 + 2**-23, 1 - 2**-24, 0.0, 3.0]
    assert torch.signbit(out[2])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_square_bw_rounds_grad_times_the_derivative_once_to_nearest(model):
    """square_bw is grad * 2x. 2 * (1.5 + 2**-7) * (1 + 2**-7) is 3.0392, which
    rounds to 3 + 3 * 2**-6 where a truncating store would give 3 + 2**-5."""
    x = torch.full((TILE,), 1.5 + 2**-7, dtype=torch.bfloat16)
    grad = torch.full((TILE,), 1 + 2**-7, dtype=torch.bfloat16)
    op = BinarySfpu(MathOperation.SfpuSquareBw)
    out = _binary_sfpu(op, (x, grad), DataFormat.Float16_b, model)
    assert out[0].item() == 3 + 3 * 2**-6


def test_a_backward_op_is_refused_on_a_32_bit_dest():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="SfpuSquareBw is modelled on a Float16_b Dest only"
    ):
        _binary_sfpu(
            BinarySfpu(MathOperation.SfpuSquareBw),
            (torch.ones(TILE), torch.ones(TILE)),
            DataFormat.Float32,
            SfpuModel.Simplified,
        )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "rounding, expected",
    [
        (DstRoundingMode.Default, 1 + 2.0**-7),
        (DstRoundingMode.NearestEven, 1 + 2.0**-6),
    ],
)
def test_binary_sfpu_add_truncates_into_a_float16_b_dest_unless_rounded(
    rounding, expected, model
):
    """1 + 2**-7 + 2**-8 is a bf16 tie above an odd last bit: the store
    truncates it down, and NearestEven rounds it up."""
    a = torch.ones(TILE, dtype=torch.bfloat16)
    b = torch.full((TILE,), 2.0**-7 + 2.0**-8, dtype=torch.bfloat16)
    op = BinarySfpu(MathOperation.SfpuElwadd, rounding=rounding)
    out = _binary_sfpu(op, (a, b), DataFormat.Float16_b, model)
    assert out[0].item() == expected


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_binary_sfpu_keeps_the_sign_of_zero_except_through_mul(model):
    """-0 + -0 is -0 from L1 through Dest and back, and SFPMUL adds a +0.0,
    so 5 * -0 is +0."""
    neg_zero = torch.full((TILE,), -0.0)
    add = _binary_sfpu(
        BinarySfpu(MathOperation.SfpuElwadd),
        (neg_zero, neg_zero),
        DataFormat.Float32,
        model,
    )
    assert torch.signbit(add).all()
    mul = _binary_sfpu(
        BinarySfpu(MathOperation.SfpuElwmul),
        (torch.full((TILE,), 5.0), neg_zero),
        DataFormat.Float32,
        model,
    )
    assert not torch.signbit(mul).any()


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "mathop, value, expected",
    [
        (MathOperation.SfpuElwLeftShift, 1, [-(2**31), 0, 0, 2]),
        (MathOperation.SfpuElwRightShift, -(2**31), [-1, 0, 0, -(2**30)]),
        (MathOperation.SfpuElwLogicalRightShift, -(2**31), [1, 0, 0, 2**30]),
    ],
)
def test_binary_sfpu_shift_amount_outside_0_to_31_gives_0(
    mathop, value, expected, model
):
    """Shifts of 31, 32, -1 and 1 places: the kernel guards the amount to
    [0, 31] and leaves 0 outside it."""
    values = torch.full((TILE,), value, dtype=torch.int32)
    amount = _tile_repeating([31, 32, -1, 1], torch.int32)
    out = _binary_sfpu(
        BinarySfpu(mathop),
        (values, amount),
        DataFormat.Int32,
        model,
        twos_complement=True,
    )
    assert out[:4].tolist() == expected


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "mathop, fill",
    [(MathOperation.SfpuMask, 0.0), (MathOperation.SfpuMaskPosinf, float("inf"))],
)
def test_binary_sfpu_mask_fills_where_the_next_tile_is_a_zero(mathop, fill, model):
    """A -0.0 mask is a zero too. Elsewhere the data tile keeps its value."""
    data = torch.full((TILE,), 7.0)
    mask = _tile_repeating([0.0, -0.0, 2.0], torch.float32)
    out = _binary_sfpu(BinarySfpu(mathop), (data, mask), DataFormat.Float32, model)
    assert out[:3].tolist() == [fill, fill, 7.0]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_binary_sfpu_add_top_row_adds_the_top_four_rows_of_faces_0_and_1(model):
    a = torch.full((TILE,), 1.0)
    b = torch.full((TILE,), 2.0)
    out = _binary_sfpu(
        BinarySfpu(MathOperation.SfpuAddTopRow), (a, b), DataFormat.Float32, model
    ).reshape(4, 16, 16)
    assert torch.all(out[:2, :4] == 3.0)
    assert torch.all(out[:2, 4:] == 1.0)
    assert torch.all(out[2:] == 1.0)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_binary_sfpu_sign_magnitude_add_reads_and_writes_sign_magnitude_words(model):
    """0x80000005 is -5 as a sign-magnitude word, and -5 + 3 is -2, 0x80000002."""
    a = torch.full((TILE,), -(2**31) + 5, dtype=torch.int32)
    b = torch.full((TILE,), 3, dtype=torch.int32)
    op = BinarySfpu(MathOperation.SfpuElwadd, sign_magnitude=True)
    out = _binary_sfpu(op, (a, b), DataFormat.Int32, model, twos_complement=True)
    assert out[0].item() == -(2**31) + 2


_SMAG = -(2**31)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "mathop, expected",
    [
        (MathOperation.SfpuBitwiseAnd, 3),
        (MathOperation.SfpuBitwiseOr, _SMAG + 5),
        (MathOperation.SfpuBitwiseXor, _SMAG + 8),
        (MathOperation.SfpuElwGt, 0),
        (MathOperation.SfpuElwLt, 1),
        (MathOperation.SfpuDivInt32, _SMAG + 1),
        (MathOperation.SfpuDivInt32Floor, _SMAG + 2),
        (MathOperation.SfpuFmodInt32, _SMAG + 2),
        (MathOperation.SfpuRemainderInt32, 1),
    ],
    ids=lambda v: v.name if isinstance(v, MathOperation) else None,
)
def test_binary_sfpu_sign_magnitude_int_op_runs_on_the_twos_complement_value(
    mathop, expected, model
):
    """0x80000005 is -5 as a sign-magnitude word. The kernel casts it to
    two's complement -5, runs the op with 3, and casts the result back."""
    a = torch.full((TILE,), _SMAG + 5, dtype=torch.int32)
    b = torch.full((TILE,), 3, dtype=torch.int32)
    op = BinarySfpu(mathop, sign_magnitude=True)
    out = _binary_sfpu(op, (a, b), DataFormat.Int32, model, twos_complement=True)
    assert out[0].item() == expected


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "mathop", [MathOperation.SfpuElwadd, MathOperation.SfpuElwmul], ids=lambda m: m.name
)
@pytest.mark.parametrize(
    "num_faces, face_r_dim", [(1, 16), (2, 1), (2, 2)], ids=["16x16", "1x32", "2x32"]
)
def test_binary_sfpu_on_a_tile_within_one_face_matches_a_32x32_tile(
    num_faces, face_r_dim, mathop, model
):
    """A tile smaller than 32x32 in VectorMode.None_ gives the lanes a 32x32
    tile with the same leading datums gives."""
    datums = num_faces * face_r_dim * 16
    generator = torch.Generator().manual_seed(7)
    a, b = (
        (torch.rand(TILE, generator=generator) * 500 - 250).to(torch.bfloat16)
        for _ in range(2)
    )
    whole = _binary_sfpu(BinarySfpu(mathop), (a, b), DataFormat.Float16_b, model)
    op = BinarySfpu(mathop, vector_mode=VectorMode.None_)
    small = _binary_sfpu(
        op,
        (a[:datums], b[:datums]),
        DataFormat.Float16_b,
        model,
        num_faces=num_faces,
        face_r_dim=face_r_dim,
    )
    assert torch.equal(small, whole[:datums])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_binary_sfpu_in_vector_mode_none_writes_face_0_only(model):
    """1 + 2 in face 0. Faces 1 to 3 keep operand A, which tile 0 held."""
    a = torch.ones(TILE)
    b = torch.full((TILE,), 2.0)
    op = BinarySfpu(MathOperation.SfpuElwadd, vector_mode=VectorMode.None_)
    out = _binary_sfpu(op, (a, b), DataFormat.Float32, model)
    assert torch.all(out[:256] == 3.0)
    assert torch.all(out[256:] == 1.0)


@pytest.mark.parametrize(
    "vector_mode, num_faces, face_r_dim",
    [(VectorMode.RC, 2, 1), (VectorMode.None_, 2, 16)],
    ids=["1x32_in_rc", "32x16_past_one_face"],
)
def test_binary_sfpu_refuses_a_small_tile_outside_face_0(
    vector_mode, num_faces, face_r_dim
):
    datums = num_faces * face_r_dim * 16
    op = BinarySfpu(MathOperation.SfpuElwadd, vector_mode=vector_mode)
    with pytest.raises(ValueError, match="VectorMode.None_"):
        _binary_sfpu(
            op,
            (torch.ones(datums), torch.ones(datums)),
            DataFormat.Float32,
            SfpuModel.Granular,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
        )


def test_binary_sfpu_int8_input_requant_reads_operand_a_as_a_uint8_byte():
    """The kernel unbiases the byte with an XOR: 0x85 is 5, times 2 is 10.
    The byte lands in a UInt8 Dest and the scale in the Float32 one."""
    byte = torch.full((TILE,), 0x85, dtype=torch.uint8)
    scale = torch.full((TILE,), 2.0)
    out = _binary_sfpu(
        BinarySfpu(MathOperation.SfpuRequantInt8In),
        (byte, scale),
        [DataFormat.UInt8, DataFormat.Float32],
        SfpuModel.Granular,
        out=DataFormat.Int32,
        dest_format=DataFormat.Float32,
        twos_complement=True,
    )
    assert out[0].item() == 10


@pytest.mark.parametrize(
    "fmt, mathop",
    [
        (DataFormat.Float32, MathOperation.SfpuElwsub),
        (DataFormat.Float16_b, MathOperation.SfpuElwrsub),
        (DataFormat.Float16_b, MathOperation.SfpuElwmul),
        (DataFormat.Float32, MathOperation.SfpuCopyDest),
        (DataFormat.Int32, MathOperation.SfpuElwadd),
        (DataFormat.Int32, MathOperation.SfpuRsubInt32),
        (DataFormat.Int32, MathOperation.SfpuBitwiseOr),
        (DataFormat.Int32, MathOperation.SfpuElwRightShift),
    ],
)
@pytest.mark.parametrize("src0, src1, dst", [(0, 1, 0), (2, 3, 1)])
def test_binary_sfpu_models_agree(fmt, mathop, src0, src1, dst):
    generator = torch.Generator().manual_seed(11)
    tiles = max(src0, src1, dst) + 1
    if fmt == DataFormat.Int32:
        operands = [
            torch.randint(
                -(2**31), 2**31, (2 * TILE,), generator=generator, dtype=torch.int64
            ).to(torch.int32)
            for _ in range(tiles)
        ]
        operands[src1] = torch.randint(-40, 40, (2 * TILE,), generator=generator).to(
            torch.int32
        )
    else:
        operands = [
            (torch.rand(2 * TILE, generator=generator) * 200 - 100).to(format_dict[fmt])
            for _ in range(tiles)
        ]
    op = BinarySfpu(mathop, src0, src1, dst)
    kwargs = dict(twos_complement=True) if fmt == DataFormat.Int32 else {}
    granular = _binary_sfpu(op, operands, fmt, SfpuModel.Granular, **kwargs)
    simplified = _binary_sfpu(op, operands, fmt, SfpuModel.Simplified, **kwargs)
    assert torch.equal(granular, simplified)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            dict(mathop=MathOperation.SfpuAddTopRow, vector_mode=VectorMode.C),
            "not modelled",
        ),
        (
            dict(
                mathop=MathOperation.SfpuElwadd,
                vector_mode=VectorMode.None_,
                bcast=BroadcastType.Column,
            ),
            "not modelled",
        ),
        (dict(mathop=MathOperation.SfpuElwdiv, bcast=BroadcastType.Column), "bcast"),
        (
            dict(mathop=MathOperation.SfpuElwmul, rounding=DstRoundingMode.NearestEven),
            "rounds by its kernel",
        ),
        (dict(mathop=MathOperation.SfpuGcd, sign_magnitude=True), "sign-magnitude"),
        (dict(mathop=MathOperation.SfpuMask, src0=0, src1=2, dst=0), "src0 \\+ 1"),
    ],
    ids=[
        "vector_mode",
        "vector_mode_bcast",
        "bcast",
        "rounding",
        "sign_magnitude",
        "mask_layout",
    ],
)
def test_binary_sfpu_refuses_what_its_kernel_does_not_do(kwargs, match):
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match=match
    ):  # allow-pytest.raises: host-only test
        BinarySfpu(**kwargs)


def _on_srcs(op, operands, fmt, model=SfpuModel.Granular, out=None, trace=None):
    """`operands` unpacked to SrcS as `fmt`, the op, and the pack from SrcS."""
    golden = get_golden(SfpuSpec(op, unpack_to_srcs=True), QUASAR)
    return golden.run(
        operands,
        fmt,
        out or fmt,
        dest_acc=fmt.is_32_bit(),
        sfpu_model=model,
        trace=trace,
    ).flatten()


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_add_into_a_float16_b_srcs_truncates(model):
    """1 + 2**-7 plus 3 * 2**-9 is above the tie, so rounding would go up. The
    default rounding leaves the sum to the store, which keeps 1 + 2**-7."""
    a = torch.full((TILE,), 1 + 2**-7, dtype=torch.bfloat16)
    b = torch.full((TILE,), 3 * 2**-9, dtype=torch.bfloat16)
    out = _on_srcs(Add(), [a, b], DataFormat.Float16_b, model)
    assert out[0].item() == 1 + 2**-7


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_add_into_a_float16_srcs_narrows_toward_zero(model):
    """1 + 2**-10 plus 3 * 2**-12 is above the Float16 tie, so rounding would
    go up. The store keeps 1 + 2**-10, and -(1 + 2**-10) the same way."""
    a = torch.tensor([1 + 2**-10, -(1 + 2**-10)] * (TILE // 2), dtype=torch.float16)
    b = torch.tensor([3 * 2**-12, -3 * 2**-12] * (TILE // 2), dtype=torch.float16)
    out = _on_srcs(Add(), [a, b], DataFormat.Float16, model)
    assert out[:2].tolist() == [1 + 2**-10, -(1 + 2**-10)]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_int32_add_on_srcs_wraps_and_has_no_most_negative(model):
    """The sum wraps as two's complement. Cast back to sign-magnitude, -2**31
    saturates to -(2**31 - 1)."""
    a = _tile_repeating([2**31 - 1, 2**31 - 1, -5], torch.int32)
    b = _tile_repeating([1, 2, 3], torch.int32)
    out = _on_srcs(Add(), [a, b], DataFormat.Int32, model)
    assert out[:3].tolist() == [-(2**31 - 1), -(2**31) + 1, -2]


def test_srcs_models_agree_on_random_tiles():
    torch.manual_seed(5)
    for fmt in (DataFormat.Float32, DataFormat.Float16_b, DataFormat.Int32):
        if fmt == DataFormat.Int32:
            a, b = (
                torch.randint(-(2**31) + 1, 2**31 - 1, (2 * TILE,), dtype=torch.int32)
                for _ in range(2)
            )
            ops = (Add(),)
        else:
            a, b = (
                (
                    torch.randn(2 * TILE, dtype=torch.float64)
                    * torch.pow(2.0, torch.randint(-70, 64, (2 * TILE,)).double())
                ).to(format_dict[fmt])
                for _ in range(2)
            )
            ops = (Add(), Square())
        for op in ops:
            operands = [a, b][: op.inputs]
            granular, simplified = (
                _on_srcs(op, operands, fmt, m).double() for m in SfpuModel
            )
            assert torch.equal(granular, simplified), (fmt, op)


def test_sfpu_golden_unpacks_to_srcs_runs_the_op_and_packs_from_it():
    trace = []
    ones = torch.ones(TILE)
    _on_srcs(Add(), [ones, ones], DataFormat.Float32, trace=trace)
    assert [r.name for r in trace] == [
        "l1_to_srcS(in0)",
        "l1_to_srcS(in1)",
        "add(srcS2)",
        "srcs_to_l1(out)",
    ]


def test_an_mx_operand_for_srcs_is_laid_out_in_slices():
    """Eight 144-byte slices a tile, where the tile layout is 1056 bytes."""
    golden = get_golden(SfpuSpec(Square(), unpack_to_srcs=True), QUASAR)
    (image,) = golden.pack_stimuli(torch.ones(TILE), DataFormat.MxFp8P)
    assert len(image) == 8 * 144


@pytest.mark.parametrize(
    "op, unpack_to_srcs, match",
    [
        (Add(), False, "Add on Dest"),
        (Typecast(DataFormat.Int32, DataFormat.Float32), True, "Typecast on SrcS"),
        (Fill(1.0), True, "Fill on SrcS"),
    ],
    ids=["add_on_dest", "typecast_on_srcs", "fill_on_srcs"],
)
def test_sfpu_op_where_it_is_not_modelled_is_refused(op, unpack_to_srcs, match):
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match=match
    ):  # allow-pytest.raises: host-only test
        get_golden(SfpuSpec(op, unpack_to_srcs=unpack_to_srcs), QUASAR)


@pytest.mark.parametrize("arch", [WORMHOLE, BLACKHOLE], ids=lambda a: a.name)
def test_wormhole_and_blackhole_model_the_multiplier_split(arch):
    """Their multiply runs as fidelity phases: no exact product warning, and
    fidelity changes the answer."""
    torch.manual_seed(0)
    a, b = torch.randn(TILE), torch.randn(TILE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo = MatmulGolden(MathFidelity.LoFi, arch=arch).run(
            [a, b], DataFormat.Float16_b, DataFormat.Float16_b
        )
        hi = MatmulGolden(MathFidelity.HiFi4, arch=arch).run(
            [a, b], DataFormat.Float16_b, DataFormat.Float16_b
        )
    assert not [w for w in caught if "exact product" in str(w.message)]
    assert not torch.equal(lo, hi), "fidelity should change the result"


def test_wormhole_promotes_the_outlier_combination_to_a_32_bit_dest():
    """TestConfig forces dest_acc on for an exponent-B input with a Float16
    output on every architecture but Quasar, so the device runs a 32-bit Dest
    whatever the test asked for. Quasar is exempt and keeps the bf16 Dest."""
    a = torch.full((TILE,), 1 + 2**-7)
    b = torch.ones(TILE)
    wh = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.HiFi4, arch=WORMHOLE)
    qs = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.HiFi4, arch=QUASAR)
    # Elwadd, so no unmodelled-split warning: eltwise only warns for Elwmul.
    out_wh = wh.run([a, b], DataFormat.Float16_b, DataFormat.Float16)
    out_qs = qs.run([a, b], DataFormat.Float16_b, DataFormat.Float16)
    assert wh.last_dest_format is DataFormat.Float32
    assert out_wh.flatten()[0].item() == 1 + 1 + 2**-7
    assert qs.last_dest_format is DataFormat.Float16_b
    assert out_qs.flatten()[0].item() == 2.0


def test_the_promotion_never_asks_which_chip_the_session_targets(monkeypatch):
    """``effective_dest_acc`` defaults to the chip the session targets, and a
    host test drives all three architectures' blocks from one session. So the
    golden passes its own, and the default must never be reached: left to it,
    the suite would answer correctly only for whichever chip it ran on."""

    def refuse():
        raise AssertionError("the golden must pass its own architecture")

    monkeypatch.setattr(data_format_inference, "get_chip_architecture", refuse)
    a = torch.full((TILE,), 1 + 2**-7)
    b = torch.ones(TILE)
    for arch, dest_format in (
        (WORMHOLE, DataFormat.Float32),
        (BLACKHOLE, DataFormat.Float32),
        (QUASAR, DataFormat.Float16_b),
    ):
        golden = EltwiseBinaryGolden(
            MathOperation.Elwadd, MathFidelity.HiFi4, arch=arch
        )
        golden.run([a, b], DataFormat.Float16_b, DataFormat.Float16)
        assert golden.last_dest_format is dest_format


@pytest.mark.parametrize("arch", [WORMHOLE, BLACKHOLE], ids=["Wormhole", "Blackhole"])
def test_the_promotion_blames_itself_not_the_caller_s_dest_acc(arch):
    """The promotion runs before the Dest format is resolved, so without this
    the caller who passed dest_acc=False is told to pass dest_acc=False."""
    a = torch.ones(TILE)
    golden = EltwiseBinaryGolden(MathOperation.Elwadd, MathFidelity.LoFi, arch=arch)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="promotes to dest_acc=Yes"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [a, a],
            DataFormat.Float16_b,
            DataFormat.Float16,
            dest_acc=False,
            dest_format=DataFormat.Float16_b,
        )
    # A 32-bit dest_format matches what the promotion runs, so it is accepted.
    golden.run(
        [a, a],
        DataFormat.Float16_b,
        DataFormat.Float16,
        dest_acc=False,
        dest_format=DataFormat.Float32,
    )
    assert golden.last_dest_format is DataFormat.Float32


def test_dry_run_reports_both_a_missing_input_and_a_spare_one():
    """The loud half and the quiet half, from the same two primitives the
    callers that raise their own wording use."""
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    chain = golden.build_chain(_config(golden, 2))
    assert chain.inputs() == [In(0), In(1)]
    assert chain.dry_run([In(0), In(1)]) == []
    assert any("read before" in p for p in chain.dry_run([In(0)]))
    assert any("nothing reads it" in p for p in chain.dry_run([In(0), In(1), In(2)]))


def test_last_chain_and_dest_format_are_readable_before_any_run():
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    assert golden.last_chain is None
    assert golden.last_dest_format is None


def _welfords(op, rows, fmt, model):
    """Tiles whose rows are `rows`, a [32 * tiles, 32] stack of tile rows, run
    through `op` in a Dest of `fmt`, as [tile, row, column]."""
    tiles = rows.shape[0] // 32
    dest = (rows.reshape(tiles, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(-1)).to(
        format_dict[fmt]
    )
    out = (
        get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR)
        .run(
            dest,
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=fmt,
            sfpu_model=model,
        )
        .to(torch.float64)
    )
    return (
        out.reshape(tiles, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(tiles, 32, 32)
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_welfords_row_layout_writes_mean_and_variance_to_row_0(model):
    """Rows 0 to 63 of every column hold 0 to 63: mean 31.5, population
    variance (64**2 - 1) / 12. Rows 1 to 3 of both tiles are zeroed."""
    rows = torch.arange(64, dtype=torch.float64).reshape(64, 1).expand(64, 32)
    out = _welfords(Welfords(), rows.clone(), DataFormat.Float32, model)
    assert torch.equal(out[0, 0], torch.full((32,), 31.5, dtype=torch.float64))
    assert torch.allclose(
        out[1, 0], torch.full((32,), (64**2 - 1) / 12, dtype=torch.float64)
    )
    assert not out[:, 1:4].any()


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_welfords_folds_only_the_last_tiles_window(model):
    """Of the second tile only rows 5 and 6 count, which hold 100."""
    rows = torch.zeros(64, 32, dtype=torch.float64)
    rows[37:39] = 100.0
    rows[39:] = 1e6
    op = Welfords(last_tile_rows=range(5, 7))
    out = _welfords(op, rows, DataFormat.Float32, model)
    expected = torch.tensor(200.0 / 34, dtype=torch.float32).item()
    assert torch.allclose(out[0, 0], torch.full((32,), expected, dtype=torch.float64))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_welfords_state_saved_to_a_float16_b_dest_truncates(model):
    """The running mean passes through Dest at the save, so a Float16_b
    Dest truncates it. One 1.375 among 64 rows of 1.0 puts it near
    1 + 3 * 2**-9, which rounds up to 1 + 2**-7 but truncates to 1.0. The
    saved lanes sit in group slot 2, at Dest rows 8 to 11, the even columns."""
    rows = torch.ones(96, 32, dtype=torch.float64)
    rows[0] = 1.375
    op = Welfords(
        layout=WelfordsLayout.FACE,
        final=WelfordsSlot(dst=1),
        save_after_tiles=2,
        state=WelfordsSlot(dst=0, group=2),
    )
    out = _welfords(op, rows, DataFormat.Float16_b, model)
    assert out[0, 8, 0].item() == 1.0


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize(
    "op",
    [
        Welfords(),
        Welfords(tiles_per_block=2, last_tile_rows=range(3, 29)),
        Welfords(
            layout=WelfordsLayout.FACE,
            final=WelfordsSlot(dst=1, group=3),
            save_after_tiles=3,
            state=WelfordsSlot(dst=0, group=5),
        ),
    ],
    ids=["row", "blocked_partial", "face_save"],
)
def test_welfords_models_agree(op, fmt):
    generator = torch.Generator().manual_seed(11)
    rows = torch.rand(128, 32, generator=generator, dtype=torch.float64) * 8 - 2
    granular = _welfords(op, rows, fmt, SfpuModel.Granular)
    simplified = _welfords(op, rows, fmt, SfpuModel.Simplified)
    assert torch.equal(granular, simplified)


def test_welfords_two_pass_stream_row_writes_mean_and_variance_to_row_0():
    """Two sections of two tiles, the last tile folding rows 4 to 19. The
    result lands in the last section, rows 1 to 3 cleared, and the tiles
    before it pass through."""
    generator = torch.Generator().manual_seed(5)
    rows = torch.rand(128, 32, generator=generator, dtype=torch.float64) * 4 - 1
    rows = rows.float().double()
    op = WelfordsTwoPass(tiles_per_block=2, last_tile_rows=range(4, 20))
    out = _welfords(op, rows.clone(), DataFormat.Float32, SfpuModel.Simplified)
    folded = torch.cat([rows[:96], rows[100:116]])
    mean = folded.mean(dim=0).float().double()
    variance = ((folded - folded.mean(dim=0)) ** 2).mean(dim=0).float().double()
    assert torch.equal(out[2, 0], mean)
    assert torch.equal(out[3, 0], variance)
    assert not out[2:, 1:4].any()
    assert torch.equal(out[:2].reshape(64, 32), rows[:64])


def test_welfords_two_pass_switch_keeps_each_block_in_its_group():
    """Block A is all 1.0 and block B all 3.0 but for one row of 5.0, so A's
    mean and variance are 1 and 0, and B's mean and M2 sit in group 6."""
    rows = torch.ones(128, 32, dtype=torch.float64)
    rows[64:] = 3.0
    rows[64] = 5.0
    op = WelfordsTwoPass(
        mode=TwoPassMode.SWITCH, stats_block_tiles=2, group_a=1, group_b=6
    )
    out = _welfords(op, rows, DataFormat.Float32, SfpuModel.Simplified)
    mean_b = 3.0 + 2.0 / 64
    m2_b = (5.0 - mean_b) ** 2 + 63 * (3.0 - mean_b) ** 2
    # Group g is face rows 4g to 4g + 3 in face order, its lanes the even
    # columns: group 1 is tile rows 4 to 7 of the left face, group 6 tile rows
    # 8 to 11 of the right one.
    assert bool((out[0, 4:8, 0:16:2] == 1.0).all())
    assert bool((out[1, 4:8, 0:16:2] == 0.0).all())
    assert bool((out[0, 8:12, 16:32:2] == mean_b).all())
    assert torch.allclose(
        out[1, 8:12, 16:32:2], torch.tensor(m2_b, dtype=torch.float64)
    )


def test_welfords_two_pass_is_modelled_simplified_only():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Simplified only"
    ):
        _welfords(
            WelfordsTwoPass(),
            torch.zeros(32, 32, dtype=torch.float64),
            DataFormat.Float32,
            SfpuModel.Granular,
        )


_HALF_BITS, _ONE_BITS = 0x3F000000, 0x3F800000


def _ema(op, rows, dest_acc, model):
    """Float16_b tiles whose rows are `rows`, a [32 * tiles, 32] stack, run
    through `op` from SrcA into a Float32 Dest with `dest_acc`, else a
    Float16_b one, and packed in the Dest format, as [tile, row, column]."""
    tiles = rows.shape[0] // 32
    fmt = DataFormat.Float16_b
    tilized = rows.reshape(tiles, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(-1)
    out = (
        get_golden(SfpuSpec(op, unpack_to_dest=False), QUASAR)
        .run(
            tilized.to(torch.bfloat16),
            fmt,
            DataFormat.Float32 if dest_acc else fmt,
            dest_acc=dest_acc,
            sfpu_model=model,
        )
        .to(torch.float64)
    )
    return (
        out.reshape(tiles, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(tiles, 32, 32)
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_ema_carries_the_chain_across_tiles(model):
    """With alpha 0.5 and beta 1, a 2 in row 0 and zeros below halve down
    every column, through the second tile too."""
    rows = torch.zeros(64, 32, dtype=torch.float64)
    rows[0] = 2.0
    out = _ema(Ema(_HALF_BITS, _ONE_BITS), rows, True, model).reshape(64, 32)
    expected = (2.0 * 0.5 ** torch.arange(64, dtype=torch.float64)).reshape(64, 1)
    assert torch.equal(out, expected.expand(64, 32))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_ema_store_to_a_float16_b_dest_truncates(model):
    """Row 1 is 0.5 * (1 + 3 * 2**-7) + 1 = 1.5 + 3 * 2**-8, which the store
    truncates to 1.5 + 2**-7 where rounding would give 1.5 + 2**-6."""
    rows = torch.zeros(32, 32, dtype=torch.float64)
    rows[0] = 1 + 3 * 2.0**-7
    rows[1] = 1.0
    out = _ema(Ema(_HALF_BITS, _ONE_BITS), rows, False, model)
    assert torch.equal(out[0, 1], torch.full((32,), 1.5 + 2.0**-7, dtype=torch.float64))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_ema_transpose_dest_runs_down_the_input_rows(model):
    """transpose_dest makes the chain run along each input row instead."""
    generator = torch.Generator().manual_seed(5)
    rows = (torch.rand(64, 32, generator=generator, dtype=torch.float64) * 8 - 4).to(
        torch.bfloat16
    )
    transposed = rows.reshape(2, 32, 32).transpose(1, 2).reshape(64, 32)
    op = Ema(_HALF_BITS, _ONE_BITS)
    expected = _ema(op, transposed.double(), False, model)
    out = _ema(
        dataclasses.replace(op, transpose_dest=Transpose.Yes),
        rows.double(),
        False,
        model,
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_ema_chain_per_tile_restarts_the_carry(model):
    """With the carry cleared at every tile, the halving from row 0 of the
    first tile stops at its last row and the second tile is all zeros."""
    rows = torch.zeros(64, 32, dtype=torch.float64)
    rows[0] = 2.0
    out = _ema(Ema(_HALF_BITS, _ONE_BITS, chain=EmaChain.TILE), rows, True, model)
    expected = (2.0 * 0.5 ** torch.arange(32, dtype=torch.float64)).reshape(32, 1)
    assert torch.equal(out[0], expected.expand(32, 32))
    assert torch.equal(out[1], torch.zeros(32, 32, dtype=torch.float64))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_cumsum_sums_down_each_column_of_each_tile(model):
    """Ones in every row give 1 to 32 down each column, again from 1 in the
    second tile."""
    out = _ema(Cumsum(), torch.ones(64, 32, dtype=torch.float64), True, model)
    expected = torch.arange(1, 33, dtype=torch.float64).reshape(32, 1)
    assert torch.equal(out, expected.expand(2, 32, 32))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_cumsum_carry_keeps_its_width_past_the_float16_b_store(model):
    """1 + 2**-8 is stored as 1 in a Float16_b Dest, but the carry keeps it,
    so another 2**-8 reaches 1 + 2**-7."""
    rows = torch.zeros(32, 32, dtype=torch.float64)
    rows[0] = 1.0
    rows[1:3] = 2.0**-8
    out = _ema(Cumsum(), rows, False, model)
    assert torch.equal(out[0, 1], torch.ones(32, dtype=torch.float64))
    assert torch.equal(out[0, 2], torch.full((32,), 1 + 2.0**-7, dtype=torch.float64))


_SKIP = 255


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_reshuffle_rows_adds_each_row_into_its_target(model):
    """Row i of the input lands on row 31 - i of the accumulator, and a
    skipped row adds nothing. The input tile comes back as it was."""
    generator = torch.Generator().manual_seed(3)
    rows = (torch.randint(-4, 5, (64, 32), generator=generator) / 2).double()
    mask = tuple(_SKIP if i % 5 == 0 else 31 - i for i in range(32))
    out = _ema(ReshuffleRows(mask), rows, True, model)
    expected = rows[32:].clone()
    for i, target in enumerate(mask):
        if target != _SKIP:
            expected[target] += rows[i]
    assert torch.equal(out[0], rows[:32])
    assert torch.equal(out[1], expected)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_reshuffle_rows_stores_between_adds_to_one_target(model):
    """Two rows of 2**-8 into an accumulator row of 1.0: a Float16_b Dest
    truncates 1 + 2**-8 back to 1 after each add, so the row stays 1."""
    rows = torch.zeros(64, 32, dtype=torch.float64)
    rows[0:2] = 2.0**-8
    rows[32] = 1.0
    mask = (0, 0) + (_SKIP,) * 30
    out = _ema(ReshuffleRows(mask), rows, False, model)
    assert torch.equal(out[1, 0], torch.ones(32, dtype=torch.float64))


@pytest.mark.parametrize("dest_acc", [False, True])
def test_reshuffle_rows_models_agree(dest_acc):
    generator = torch.Generator().manual_seed(19)
    rows = torch.rand(128, 32, generator=generator, dtype=torch.float64) * 8 - 4
    rows = rows.to(torch.bfloat16).double()
    mask = tuple(torch.randint(0, 40, (32,), generator=generator).tolist())
    granular = _ema(ReshuffleRows(mask), rows, dest_acc, SfpuModel.Granular)
    simplified = _ema(ReshuffleRows(mask), rows, dest_acc, SfpuModel.Simplified)
    assert torch.equal(granular, simplified)


def test_reshuffle_rows_refuses_a_short_mask():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="32 entries"
    ):
        ReshuffleRows((0, 1))


def _topk(rows, direction, stage, k=32, model=SfpuModel.Simplified, index_format=None):
    """Top-k of the [32, 32 * n] matrix `rows` beside its column numbers, the
    result tile of `stage` brought back from the kernel's transposed layout."""
    n = rows.shape[1] // 32
    index_format = index_format or TOPK_INDEX_FORMAT
    ids = torch.arange(rows.shape[1], dtype=torch.int32).repeat(32, 1)
    operands = [
        tilize_block(rows.flatten(), [32, 32 * n], DataFormat.Float16_b).flatten(),
        tilize_block(ids.flatten(), [32, 32 * n], index_format).flatten(),
    ]
    out_format = DataFormat.Float16_b if stage == TopKStage.VALUES else index_format
    out = get_golden(TopKSpec(k, direction, stage), QUASAR).run(
        operands,
        [DataFormat.Float16_b, index_format],
        out_format,
        layout=FoldLayout(n),
        sfpu_model=model,
    )
    return untilize_block(out, out_format, [32, 32]).reshape(32, 32).T


@pytest.mark.parametrize("direction", list(TopKSortDirection), ids=lambda d: d.name)
def test_topk_keeps_the_best_32_of_each_row_with_their_indices(direction):
    """Four tiles of values per row: the 32 best, best first, and the column
    each came from. Equal values keep their input order."""
    generator = torch.Generator().manual_seed(23)
    rows = torch.randint(-50, 50, (32, 128), generator=generator).to(torch.bfloat16)
    descending = direction == TopKSortDirection.Descending
    best = torch.sort(rows.float(), dim=1, descending=descending, stable=True)
    values = _topk(rows, direction, TopKStage.VALUES)
    indices = _topk(rows, direction, TopKStage.INDICES)
    assert torch.equal(values.float(), best.values[:, :32])
    assert torch.equal(indices.long(), best.indices[:, :32])


def test_topk_is_modelled_simplified_only():
    rows = torch.zeros(32, 64, dtype=torch.bfloat16)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Simplified only"
    ):
        _topk(
            rows,
            TopKSortDirection.Descending,
            TopKStage.VALUES,
            model=SfpuModel.Granular,
        )


def test_topk_refuses_a_k_that_is_not_one_tile():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="k is 32"
    ):
        get_golden(TopKSpec(16, TopKSortDirection.Descending, TopKStage.VALUES), QUASAR)


def test_topk_refuses_index_tiles_of_another_format():
    rows = torch.zeros(32, 64, dtype=torch.bfloat16)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="index tiles are"
    ):
        _topk(
            rows,
            TopKSortDirection.Descending,
            TopKStage.VALUES,
            index_format=DataFormat.Int32,
        )


def _topk_xl(chunks, k, stage, model=SfpuModel.Simplified, padding=float("-inf")):
    """topk_xl of the rows in `chunks`, ``[row, chunk, value]``, each chunk
    laid out as the kernel reads it: its own tiles, `padding` past `k`."""
    num_rows, num_chunks, _ = chunks.shape
    region = xl_tiles_per_chunk(k) * TILE
    padded = torch.full((num_rows, num_chunks, region), padding)
    padded[:, :, :k] = chunks
    out_format = (
        DataFormat.Float32 if stage == TopKStage.VALUES else TOPK_XL_INDEX_FORMAT
    )
    out = get_golden(TopKXLSpec(k, stage), QUASAR).run(
        [padded.flatten().to(torch.bfloat16)],
        DataFormat.Float16_b,
        out_format,
        layout=FoldLayout(num_chunks),
        dest_acc=DestAccumulation.Yes,
        sfpu_model=model,
    )
    return out.reshape(num_rows, region)


@pytest.mark.parametrize("k", [512, 1024, 2048])
def test_topk_xl_keeps_the_k_largest_of_each_row_with_their_positions(k):
    """Three chunks per row: the k largest, best first, each with its position
    in the row counted across chunks, and -inf past k."""
    generator = torch.Generator().manual_seed(29)
    chunks = torch.randn(2, 3, k, generator=generator).to(torch.bfloat16).float()
    rows = chunks.reshape(2, -1)
    best = torch.sort(rows, dim=1, descending=True, stable=True)
    values = _topk_xl(chunks, k, TopKStage.VALUES)
    indices = _topk_xl(chunks, k, TopKStage.INDICES)
    assert torch.equal(values[:, :k], best.values[:, :k])
    assert torch.equal(indices[:, :k].long(), best.indices[:, :k])
    assert bool((values[:, k:] == float("-inf")).all())


def test_topk_xl_reads_no_padding_lane():
    """A chunk of 512 fills half a tile. The other half is not part of the
    row, so it never competes, whatever it holds."""
    chunks = torch.full((1, 2, 512), -1.0)
    chunks[0, 1, :3] = torch.tensor([5.0, 7.0, 6.0])
    indices = _topk_xl(chunks, 512, TopKStage.INDICES, padding=100.0)[0, :512]
    values = _topk_xl(chunks, 512, TopKStage.VALUES, padding=100.0)[0, :512]
    assert indices[:3].tolist() == [513, 514, 512]
    assert values[:3].tolist() == [7.0, 6.0, 5.0]
    assert bool((indices < 1024).all())


def test_topk_xl_keeps_equal_values_in_row_order():
    chunks = torch.full((1, 2, 512), 3.0)
    indices = _topk_xl(chunks, 512, TopKStage.INDICES)[0, :512]
    assert indices.tolist() == list(range(512))


def test_topk_xl_is_modelled_simplified_only():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Simplified only"
    ):
        _topk_xl(
            torch.zeros(1, 1, 512), 512, TopKStage.VALUES, model=SfpuModel.Granular
        )


@pytest.mark.parametrize("dest_acc", [False, True])
def test_cumsum_models_agree(dest_acc):
    generator = torch.Generator().manual_seed(17)
    rows = torch.rand(64, 32, generator=generator, dtype=torch.float64) * 8 - 4
    rows = rows.to(torch.bfloat16).double()
    granular = _ema(Cumsum(), rows, dest_acc, SfpuModel.Granular)
    simplified = _ema(Cumsum(), rows, dest_acc, SfpuModel.Simplified)
    assert torch.equal(granular, simplified)


@pytest.mark.parametrize("dest_acc", [False, True])
@pytest.mark.parametrize("transpose", [Transpose.No, Transpose.Yes])
def test_ema_models_agree(dest_acc, transpose):
    generator = torch.Generator().manual_seed(13)
    rows = torch.rand(96, 32, generator=generator, dtype=torch.float64) * 8 - 4
    rows = rows.to(torch.bfloat16).double()
    op = Ema(0x3F19999A, 0x3ECCCCCC, transpose)
    granular = _ema(op, rows, dest_acc, SfpuModel.Granular)
    simplified = _ema(op, rows, dest_acc, SfpuModel.Simplified)
    assert torch.equal(granular, simplified)


def _bcast(op, tiles, fmt, model):
    """Row-major [32, 32] `tiles` unpacked straight into a Dest of `fmt` and
    run through `op`, as a list of [32, 32] tiles."""
    tilized = torch.cat(
        [t.reshape(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(-1) for t in tiles]
    ).to(format_dict[fmt])
    out = (
        get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR)
        .run(
            tilized,
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=fmt,
            sfpu_model=model,
        )
        .to(torch.float64)
    )
    return list(
        out.reshape(len(tiles), 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(-1, 32, 32)
    )


def _bcast_tiles(seed):
    generator = torch.Generator().manual_seed(seed)
    tiles = [
        (torch.rand(32, 32, generator=generator, dtype=torch.float64) * 8 - 4)
        .to(torch.bfloat16)
        .double()
        for _ in range(4)
    ]
    for tile in tiles[1:]:
        tile[:, 0] = tile[:, 0].abs() + 0.25
    return tiles


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_bcast_col_reads_only_column_0(model):
    """An Inf or a NaN outside column 0 of the column tile never reaches
    the result."""
    tiles = _bcast_tiles(1)
    tiles[1][:, 1::2] = float("inf")
    tiles[1][:, 2::2] = float("nan")
    out = _bcast(
        SfpuBinaryBcast(BcastKernel.COL_FULL), tiles, DataFormat.Float32, model
    )
    expected = (tiles[0] * tiles[1][:, :1]).to(torch.float32).double()
    assert torch.equal(out[0], expected)
    assert torch.equal(out[2], tiles[2])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_bcast_col_band_writes_one_band(model):
    """Data rows 8 to 11 take column 0 of rows 4 to 7 of the column tile,
    and every other row comes back as it was."""
    tiles = _bcast_tiles(2)
    op = SfpuBinaryBcast(
        BcastKernel.COL_BAND, MathOperation.SfpuElwadd, data_band=2, bcast_band=1
    )
    out = _bcast(op, tiles, DataFormat.Float32, model)
    expected = tiles[0].clone()
    expected[8:12] = (tiles[0][8:12] + tiles[1][4:8, :1]).to(torch.float32).double()
    assert torch.equal(out[0], expected)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_bcast_normalize_scalar_reads_element_0_0(model):
    tiles = _bcast_tiles(3)
    tiles[1][1:, 0] = float("nan")
    tiles[2][1:, 0] = float("inf")
    out = _bcast(
        SfpuBinaryBcast(BcastKernel.NORMALIZE_SCALAR), tiles, DataFormat.Float32, model
    )
    centred = (tiles[0] - tiles[1][0, 0]).to(torch.float32).double()
    assert torch.equal(out[0], (centred * tiles[2][0, 0]).to(torch.float32).double())


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_bcast_store_to_a_float16_b_dest_truncates(model):
    """1 + 3 * 2**-8 truncates to 1 + 2**-7, where rounding would give
    1 + 2**-6."""
    tiles = [torch.ones(32, 32, dtype=torch.float64) for _ in range(2)]
    tiles[1][:, 0] = 3 * 2.0**-8
    op = SfpuBinaryBcast(BcastKernel.COL_FULL, MathOperation.SfpuElwadd)
    out = _bcast(op, tiles, DataFormat.Float16_b, model)
    assert torch.equal(out[0], torch.full((32, 32), 1 + 2.0**-7, dtype=torch.float64))


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize("kernel", list(BcastKernel), ids=lambda k: k.name)
def test_bcast_models_agree(kernel, fmt):
    tiles = _bcast_tiles(4)
    bands = (3, 1) if kernel == BcastKernel.COL_BAND else (0, 0)
    op = SfpuBinaryBcast(kernel, data_band=bands[0], bcast_band=bands[1])
    granular = _bcast(op, tiles, fmt, SfpuModel.Granular)
    simplified = _bcast(op, tiles, fmt, SfpuModel.Simplified)
    assert all(torch.equal(g, s) for g, s in zip(granular, simplified))


@pytest.mark.parametrize(
    "build, match",
    [
        (
            lambda: SfpuBinaryBcast(
                BcastKernel.NORMALIZE_COL, MathOperation.SfpuElwadd
            ),
            "always runs the multiply",
        ),
        (
            lambda: SfpuBinaryBcast(BcastKernel.COL_BAND, data_band=4),
            "a band is 0 to 3",
        ),
        (
            lambda: SfpuBinaryBcast(BcastKernel.COL_FULL, bcast_band=1),
            "only COL_BAND",
        ),
        (
            lambda: SfpuBinaryBcast(BcastKernel.COL_FULL, MathOperation.SfpuElwdiv),
            "has no SfpuElwdiv",
        ),
    ],
    ids=["fused_binop", "band_range", "band_on_full", "div"],
)
def test_bcast_refuses(build, match):
    with pytest.raises(ValueError, match=match):  # allow-pytest.raises: host-only test
        build()


def test_bcast_refuses_too_few_tiles():
    tiles = _bcast_tiles(5)[:2]
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="reads 4 Dest tiles"
    ):  # allow-pytest.raises: host-only test
        _bcast(
            SfpuBinaryBcast(BcastKernel.RESIDUAL_NORMALIZE_COL),
            tiles,
            DataFormat.Float32,
            SfpuModel.Granular,
        )


def _exp(op, values, fmt, model, srcs):
    """`values`, one tile, through `op` on SrcS when `srcs`, else on a Dest
    of `fmt` it was unpacked straight to."""
    spec = SfpuSpec(op, unpack_to_dest=not srcs, unpack_to_srcs=srcs)
    return (
        get_golden(spec, QUASAR)
        .run(
            values.to(format_dict[fmt]),
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            dest_format=None if srcs else fmt,
            sfpu_model=model,
        )
        .to(torch.float64)
    )


@pytest.mark.parametrize("srcs", [False, True], ids=["dest", "srcs"])
@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_exp_accurate_path_is_within_one_ulp(model, srcs):
    """Float32 without APPROXIMATION_MODE takes the fp32 polynomial, which is
    within one fp32 ulp of e**x, and keeps the kernel's edges: +Inf stays,
    -Inf and an underflow give 0, an overflow gives +Inf and NaN passes."""
    generator = torch.Generator().manual_seed(7)
    x = (torch.rand(1024, generator=generator, dtype=torch.float64) * 170 - 85).to(
        torch.float32
    )
    x[:6] = torch.tensor([float("inf"), -float("inf"), float("nan"), 89.0, -104.0, 0.0])
    out = _exp(Exp(), x, DataFormat.Float32, model, srcs)
    reference = torch.exp(x.double()).to(torch.float32).double()
    finite = torch.isfinite(reference[6:]) & (reference[6:] > 2.0**-126)
    ulp = (out[6:] - reference[6:]).abs() / (reference[6:].abs() * 2.0**-23)
    assert bool((ulp[finite] <= 1).all())
    assert out[0] == float("inf") and out[1] == 0.0 and out[2].isnan()
    assert out[3] == float("inf") and out[4] == 0.0 and out[5] == 1.0


@pytest.mark.parametrize("srcs", [False, True], ids=["dest", "srcs"])
@pytest.mark.parametrize(
    "fmt, approx",
    [
        (DataFormat.Float32, ApproximationMode.No),
        (DataFormat.Float32, ApproximationMode.Yes),
        (DataFormat.Float16_b, ApproximationMode.Yes),
        (DataFormat.Float16_b, ApproximationMode.No),
    ],
)
def test_exp_models_agree(fmt, approx, srcs):
    generator = torch.Generator().manual_seed(8)
    x = torch.rand(1024, generator=generator, dtype=torch.float64) * 20 - 10
    granular = _exp(Exp(approx), x, fmt, SfpuModel.Granular, srcs)
    simplified = _exp(Exp(approx), x, fmt, SfpuModel.Simplified, srcs)
    assert torch.equal(granular, simplified)


def test_exp_lut_path_without_approximation_on_a_16_bit_result():
    """A 16-bit result always takes SFPNONLINEAR's exponential, whose table is
    not modelled: e**x rounded to fp32, then truncated by the store."""
    x = torch.tensor([1.0] * 1024, dtype=torch.float64)
    out = _exp(Exp(), x, DataFormat.Float16_b, SfpuModel.Granular, srcs=False)
    assert torch.equal(out, torch.full((1024,), 2.703125, dtype=torch.float64))


def test_exp_refuses_an_int_dest():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="exp on a"
    ):  # allow-pytest.raises: host-only test
        _exp(Exp(), torch.ones(1024), DataFormat.Int32, SfpuModel.Granular, srcs=False)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
def test_negative_flips_the_sign(fmt, model):
    """A sign flip, so +0.0 becomes -0.0."""
    x = torch.tensor([1.5, -2.0, 0.0, 3.25] * 256, dtype=torch.float64)
    out = (
        get_golden(SfpuSpec(Negative(), unpack_to_dest=True), QUASAR)
        .run(
            x.to(format_dict[fmt]), fmt, fmt, dest_acc=fmt.is_32_bit(), sfpu_model=model
        )
        .to(torch.float64)
    )
    assert torch.equal(out, -x)
    assert bool(torch.signbit(out[2]))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_negative_of_int32_wraps(model):
    """0 - x as a 32-bit integer, so -2**31 stays."""
    x = torch.tensor([5, -7, 0, -(2**31)] * 256, dtype=torch.int64).to(torch.int32)
    out = get_golden(SfpuSpec(Negative(), unpack_to_dest=True), QUASAR).run(
        x,
        DataFormat.Int32,
        DataFormat.Int32,
        dest_acc=True,
        sfpu_model=model,
        twos_complement=True,
    )
    assert out[:4].tolist() == [-5, 7, 0, -(2**31)]


# The edges every float unary op below is checked on: both zeros, both NaNs,
# both infinities, and halves either side of an integer.
_UNARY_EDGES = [0.0, -0.0, math.nan, -math.nan, math.inf, -math.inf, 2.5, -2.5]


def _float_unary(op, values, fmt=DataFormat.Float32, model=SfpuModel.Granular):
    """`op` on Dest from `values`, repeated to a tile, as float64."""
    x = torch.tensor((values * 1024)[:1024], dtype=torch.float32)
    return (
        get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR)
        .run(
            x.to(format_dict[fmt]), fmt, fmt, dest_acc=fmt.is_32_bit(), sfpu_model=model
        )
        .to(torch.float64)[: len(values)]
    )


def _bits_equal(a, b):
    """Equal as values, NaN equal to NaN and -0.0 apart from +0.0."""
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(
        b, dtype=torch.float64
    )
    same_nan = torch.isnan(a) & torch.isnan(b)
    return bool((same_nan | ((a == b) & (torch.signbit(a) == torch.signbit(b)))).all())


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_abs_clears_the_sign_of_zero(model):
    """SFPABS clears the sign bit, so -0.0 becomes +0.0."""
    out = _float_unary(Abs(), _UNARY_EDGES, model=model)
    assert _bits_equal(
        out, [0.0, 0.0, math.nan, math.nan, math.inf, math.inf, 2.5, 2.5]
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_signbit_reads_the_sign_of_zero_and_nan(model):
    """-0.0 and a negative NaN have their sign bit set."""
    out = _float_unary(Signbit(), _UNARY_EDGES, model=model)
    assert out.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "compare, expected",
    [
        (ZeroCompare.EQUAL, [1, 1, 0, 0, 0, 0, 0, 0]),
        (ZeroCompare.NOT_EQUAL, [0, 0, 1, 1, 1, 1, 1, 1]),
        (ZeroCompare.LESS, [0, 0, 0, 1, 0, 1, 0, 1]),
        (ZeroCompare.GREATER, [0, 0, 1, 0, 1, 0, 1, 0]),
        (ZeroCompare.LESS_EQUAL, [1, 1, 0, 1, 0, 1, 0, 1]),
        (ZeroCompare.GREATER_EQUAL, [1, 1, 1, 0, 1, 0, 1, 0]),
    ],
    ids=lambda c: c.name if isinstance(c, ZeroCompare) else None,
)
def test_zero_comp_takes_a_nan_by_its_sign(model, compare, expected):
    """-0.0 is zero, and a NaN is nonzero on the side of its sign."""
    out = _float_unary(ZeroComp(compare), _UNARY_EDGES, model=model)
    assert out.tolist() == [float(v) for v in expected]


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
@pytest.mark.parametrize(
    "op, expected",
    [
        (RoundingOp.FLOOR, [0.0, -0.0, -1.0, 2.0, -3.0, 2.0]),
        (RoundingOp.CEIL, [1.0, -0.0, -0.0, 3.0, -2.0, 3.0]),
        (RoundingOp.TRUNC, [0.0, -0.0, -0.0, 2.0, -2.0, 2.0]),
        (RoundingOp.FRAC, [0.5, 0.0, -0.5, 0.5, -0.5, 0.75]),
        (RoundingOp.ROUND, [0.0, -0.0, -0.0, 2.0, -2.0, 3.0]),
    ],
    ids=lambda o: o.name if isinstance(o, RoundingOp) else None,
)
def test_rounding_keeps_the_sign_of_a_zero_result(model, op, expected):
    """Trunc masks the fraction off, so -0.5 truncates to -0.0, and round
    breaks a tie to even."""
    out = _float_unary(Rounding(op), [0.5, -0.0, -0.5, 2.5, -2.5, 2.75], model=model)
    assert _bits_equal(out, expected)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_rounding_passes_infinities_and_nan(model):
    """An infinity and a NaN have no fraction bits, and frac of one is NaN."""
    edges = [math.nan, math.inf, -math.inf]
    for op in (RoundingOp.FLOOR, RoundingOp.CEIL, RoundingOp.TRUNC, RoundingOp.ROUND):
        assert _bits_equal(
            _float_unary(Rounding(op), edges, model=model), [math.nan] + edges[1:]
        )
    assert bool(
        torch.isnan(_float_unary(Rounding(RoundingOp.FRAC), edges, model=model)).all()
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_relu_min_and_max_against_the_threshold(model):
    """relu_min raises x to the threshold, relu_max caps it there and zeroes
    a negative. A NaN is unordered and passes both."""
    x = [-1.0, 3.0, 7.0, -0.0, math.nan]
    assert _bits_equal(
        _float_unary(ReluMin(5.0), x, model=model), [5.0, 5.0, 7.0, 5.0, math.nan]
    )
    assert _bits_equal(
        _float_unary(ReluMax(5.0), x, model=model), [0.0, 3.0, 5.0, 0.0, math.nan]
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_lrelu_scales_by_the_sign_bit(model):
    """x * 0.1 + 0.0 where the sign bit is set, rounded once to fp32, so
    -0.0 comes out +0.0."""
    out = _float_unary(Lrelu(), [-2.0, 3.0, -0.0], model=model)
    slope = torch.tensor(0.1, dtype=torch.float32).to(torch.float64)
    assert _bits_equal(out, [float((-2.0 * slope).to(torch.float32)), 3.0, 0.0])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_clamp_holds_the_high_bound_inclusive(model):
    """x below -1 is -1, x at or above 1 is 1, and a NaN passes."""
    out = _float_unary(Clamp(), [-3.0, -1.0, 0.25, 1.0, 4.0, math.nan], model=model)
    assert _bits_equal(out, [-1.0, -1.0, 0.25, 1.0, 1.0, math.nan])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_dropout_at_probability_zero_scales_every_datum(model):
    """x * 2.0 + 0.0, so -0.0 comes out +0.0."""
    out = _float_unary(Dropout(), [-1.5, -0.0, 3.0], model=model)
    assert _bits_equal(out, [-3.0, 0.0, 6.0])


def test_lrelu_on_a_float16_b_dest_truncates():
    """The fp32 product is cut to its top 16 bits by the store."""
    out = _float_unary(Lrelu(), [-3.0], DataFormat.Float16_b)
    product = torch.tensor(-3.0, dtype=torch.float32) * torch.tensor(
        0.1, dtype=torch.float32
    )
    truncated = (product.view(torch.int32) & ~0xFFFF).view(torch.float32)
    assert out.tolist() == [float(truncated)]


_FLOAT_UNARY_OPS = [
    Abs(),
    Signbit(),
    *(ZeroComp(c) for c in ZeroCompare),
    *(Rounding(o) for o in RoundingOp),
    ReluMin(),
    ReluMax(),
    Lrelu(),
    Clamp(),
]


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize("op", _FLOAT_UNARY_OPS, ids=repr)
def test_float_unary_models_agree(op, fmt):
    """Granular and Simplified give the same tile."""
    torch.manual_seed(0)
    values = (torch.randn(1024) * 8).tolist()
    values[: len(_UNARY_EDGES)] = _UNARY_EDGES
    granular = _float_unary(op, values, fmt, SfpuModel.Granular)
    simplified = _float_unary(op, values, fmt, SfpuModel.Simplified)
    assert _bits_equal(granular, simplified)


def test_float_unary_refuses_an_int_dest():
    """The float kernels are modelled on Float32 and Float16_b only."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="Abs on a"
    ):
        get_golden(SfpuSpec(Abs(), unpack_to_dest=True), QUASAR).run(
            torch.ones(1024, dtype=torch.int32),
            DataFormat.Int32,
            DataFormat.Int32,
            dest_acc=True,
        )


@pytest.mark.parametrize("fmt", [DataFormat.Float32, DataFormat.Float16_b])
@pytest.mark.parametrize("function", list(UnaryFunction), ids=lambda f: f.name)
def test_math_function_models_agree(function, fmt):
    """Granular and Simplified give the same tile."""
    torch.manual_seed(0)
    values = (torch.rand(1024) * 1.8 - 0.9).tolist()
    op = MathFunction(function)
    granular = _float_unary(op, values, fmt, SfpuModel.Granular)
    simplified = _float_unary(op, values, fmt, SfpuModel.Simplified)
    assert _bits_equal(granular, simplified)


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_math_function_is_the_correctly_rounded_fp32(model):
    """sqrt(2) rounded once to fp32."""
    out = _float_unary(MathFunction(UnaryFunction.SQRT), [2.0], model=model)
    assert out.tolist() == [float(torch.tensor(2.0**0.5, dtype=torch.float32))]


@pytest.mark.parametrize(
    "function, nearest",
    [(UnaryFunction.SQRT, False), (UnaryFunction.SIN, True)],
    ids=lambda v: v.name if isinstance(v, UnaryFunction) else None,
)
def test_math_function_bf16_rounding_follows_the_kernel(function, nearest):
    """On a Float16_b Dest a kernel that rounds to the nearest bf16 does, and
    the others leave the store to truncate."""
    x = float(torch.tensor(1.3).to(torch.bfloat16))
    exact = {UnaryFunction.SQRT: x**0.5, UnaryFunction.SIN: math.sin(x)}[function]
    fp32 = torch.tensor(exact, dtype=torch.float32)
    truncated = float((fp32.view(torch.int32) & ~0xFFFF).view(torch.float32))
    rounded = float(fp32.to(torch.bfloat16))
    out = _float_unary(MathFunction(function), [x], DataFormat.Float16_b)
    assert out.tolist() == [rounded if nearest else truncated]


def test_math_function_i0_of_an_infinity_is_infinite():
    """I0 is even and unbounded, where torch gives NaN."""
    out = _float_unary(MathFunction(UnaryFunction.I0), [math.inf, -math.inf])
    assert out.tolist() == [math.inf, math.inf]


def test_math_function_hardmish_runs_the_kernel_mads():
    """x * clamp(0.5 * x + 1, 0, 1): zero below -2, x above 0."""
    out = _float_unary(MathFunction(UnaryFunction.HARDMISH), [-3.0, -1.0, 2.0])
    assert out.tolist() == [-0.0, -0.5, 2.0]


def test_math_function_refuses_an_int_dest():
    """The float kernels are modelled on Float32 and Float16_b only."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="SQRT on a"
    ):
        get_golden(
            SfpuSpec(MathFunction(UnaryFunction.SQRT), unpack_to_dest=True), QUASAR
        ).run(
            torch.ones(1024, dtype=torch.int32),
            DataFormat.Int32,
            DataFormat.Int32,
            dest_acc=True,
        )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_unary_max_min_orders_the_zeros(model):
    """The compare is on the bits as sign and magnitude, so -0.0 is below
    +0.0: max with 0.0 lifts -0.0 to +0.0, and min keeps -0.0."""
    x = [-0.0, 0.0, -1.0, 2.0]
    high = _float_unary(UnaryMaxMin(Extremum.MAX, 0.0), x, model=model)
    low = _float_unary(UnaryMaxMin(Extremum.MIN, 0.0), x, model=model)
    assert _bits_equal(high, [0.0, 0.0, 0.0, 2.0])
    assert _bits_equal(low, [-0.0, 0.0, -1.0, 0.0])


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_unary_max_min_puts_a_positive_nan_on_top(model):
    """+NaN outranks every value, so max keeps it and min drops it."""
    x = [math.nan, 1.0]
    assert _bits_equal(
        _float_unary(UnaryMaxMin(Extremum.MAX, 5.0), x, model=model), [math.nan, 5.0]
    )
    assert _bits_equal(
        _float_unary(UnaryMaxMin(Extremum.MIN, 5.0), x, model=model), [5.0, 1.0]
    )


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_unary_max_min_on_int32_is_an_integer_compare(model):
    """The extremes of two's complement Int32 compare as integers."""
    x = torch.tensor([-5, 7, -(2**31), 2**31 - 1] * 256, dtype=torch.int64).to(
        torch.int32
    )
    out = get_golden(
        SfpuSpec(UnaryMaxMin(Extremum.MIN, 1000), unpack_to_dest=True), QUASAR
    ).run(
        x,
        DataFormat.Int32,
        DataFormat.Int32,
        dest_acc=True,
        sfpu_model=model,
        twos_complement=True,
    )
    assert out[:4].tolist() == [-5, 7, -(2**31), 1000]


@pytest.mark.parametrize(
    "fmt, values",
    [
        (DataFormat.Int32, [-5, 0, 7]),
        (DataFormat.Int16, [-5, 0, 7]),
        (DataFormat.Int8, [-5, 0, 7]),
        (DataFormat.UInt16, [65535, 0, 7]),
        (DataFormat.UInt8, [255, 0, 7]),
    ],
    ids=lambda v: v.name if isinstance(v, DataFormat) else None,
)
def test_zero_comp_and_signbit_on_an_integer_dest(fmt, values):
    """An integer compare, 1 or 0 as an integer. An unsigned value is never
    negative."""
    x = torch.tensor((values * 1024)[:1024], dtype=torch.int64)
    negative = [int(v < 0) for v in values]

    def run(op):
        return (
            get_golden(SfpuSpec(op, unpack_to_dest=True), QUASAR)
            .run(x, fmt, fmt, dest_acc=fmt.is_32_bit())[: len(values)]
            .tolist()
        )

    assert run(ZeroComp(ZeroCompare.LESS)) == negative
    assert run(ZeroComp(ZeroCompare.EQUAL)) == [int(v == 0) for v in values]
    assert run(Signbit()) == negative


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_cumprod_multiplies_down_each_column_of_each_tile(model):
    """A 2 in row 0 and a 3 in row 3 give 2, 2, 2, then 6 down to the end of
    the tile, and the second tile starts again from its own row 0."""
    rows = torch.ones(64, 32, dtype=torch.float64)
    rows[0] = 2.0
    rows[3] = 3.0
    out = _ema(Cumsum(Scan.PRODUCT), rows, True, model)
    expected = torch.full((32, 32), 6.0, dtype=torch.float64)
    expected[:3] = 2.0
    assert torch.equal(out[0], expected)
    assert torch.equal(out[1], torch.ones(32, 32, dtype=torch.float64))


@pytest.mark.parametrize("model", list(SfpuModel), ids=lambda m: m.name)
def test_mul_bcast_scalar_multiplies_the_data_tiles_by_element_0_0(model):
    """Tiles 1 and 3 take element [0, 0] of tile 0, and tiles 0 and 2 come
    back as they were."""
    tiles = _bcast_tiles(4)
    tiles[0][0, 0] = 1.5
    op = SfpuMulBcastScalar(scalar_tile=0, data_tiles=(1, 3))
    out = _bcast(op, tiles, DataFormat.Float32, model)
    for tile in (1, 3):
        assert torch.equal(out[tile], (tiles[tile] * 1.5).to(torch.float32).double())
    for tile in (0, 2):
        assert torch.equal(out[tile], tiles[tile])


def test_mul_bcast_scalar_runs_only_the_named_vectors():
    """Two vectors of the R faces: face rows 0 to 3 of faces 0 and 1."""
    tiles = _bcast_tiles(5)[:2]
    tiles[0][0, 0] = 2.0
    op = SfpuMulBcastScalar(
        scalar_tile=0, data_tiles=(1,), iterations=2, vector_mode=VectorMode.R
    )
    granular = _bcast(op, tiles, DataFormat.Float32, SfpuModel.Granular)
    simplified = _bcast(op, tiles, DataFormat.Float32, SfpuModel.Simplified)
    expected = tiles[1].clone()
    expected[:4] = expected[:4] * 2.0
    assert torch.equal(granular[1], expected)
    assert torch.equal(simplified[1], expected)


def test_eltwise_binary_runs_its_sfpu_op_on_dest_before_the_pack():
    """Elwsub then Abs gives |a - b|, which the sum alone never does."""
    generator = torch.Generator().manual_seed(17)
    a, b = (
        (torch.rand(TILE, generator=generator) * 4 - 2).to(torch.bfloat16)
        for _ in range(2)
    )
    golden = get_golden(
        EltwiseBinarySpec(MathOperation.Elwsub, MathFidelity.LoFi, sfpu=Abs()),
        QUASAR,
    )
    out = golden.run([a, b], DataFormat.Float16_b, DataFormat.Float32, dest_acc=True)
    assert torch.equal(out, (a.float() - b.float()).abs())


def test_eltwise_binary_refuses_an_sfpu_op_that_is_not_per_tile():
    with pytest.raises(
        ValueError, match="one Dest tile at a time"
    ):  # allow-pytest.raises: host-only test
        get_golden(
            EltwiseBinarySpec(
                MathOperation.Elwadd,
                MathFidelity.LoFi,
                sfpu=SfpuMulBcastScalar(scalar_tile=0, data_tiles=(1,)),
            ),
            QUASAR,
        )


def _topk_dest32(rows, direction, stage):
    """Top-k of the Float32 [32, 64] matrix `rows` through a 32-bit Dest,
    values as their fp32 words. The kernel reads every tile transposed in L1,
    so each row of `rows` is a column of its tiles, and so is the result."""
    ids = torch.arange(64, dtype=torch.int32).repeat(32, 1)

    def transposed_tiles(block, fmt):
        return torch.cat(
            [
                tilize_block(tile.T.contiguous().flatten(), [32, 32], fmt).flatten()
                for tile in block.split(32, dim=1)
            ]
        )

    operands = [
        transposed_tiles(rows, DataFormat.Float32),
        transposed_tiles(ids, DataFormat.Int32),
    ]
    out = get_golden(TopKSpec(32, direction, stage, dest=TopKDest.DEST32), QUASAR).run(
        operands,
        [DataFormat.Float32, DataFormat.Int32],
        DataFormat.Int32,
        dest_acc=True,
        twos_complement=True,
        layout=FoldLayout(2),
        sfpu_model=SfpuModel.Simplified,
    )
    words = untilize_block(out, DataFormat.Int32, [32, 32]).reshape(32, 32).T
    return words.to(torch.int32).contiguous()


@pytest.mark.parametrize("direction", list(TopKSortDirection), ids=lambda d: d.name)
def test_topk_dest32_sorts_fp32_values_with_their_bits(direction):
    """Values a Float16_b Dest would merge keep their order, and come back
    bit for bit, beside the column each came from."""
    generator = torch.Generator().manual_seed(29)
    rows = 1.0 + torch.randint(0, 2**16, (32, 64), generator=generator) * 2.0**-23
    rows = rows.to(torch.float32)
    descending = direction == TopKSortDirection.Descending
    best = torch.sort(rows, dim=1, descending=descending, stable=True)
    values = _topk_dest32(rows, direction, TopKStage.VALUES)
    indices = _topk_dest32(rows, direction, TopKStage.INDICES)
    assert torch.equal(values.view(torch.float32), best.values[:, :32])
    assert torch.equal(indices.long(), best.indices[:, :32])


def _mul_reduce_scalar(data, in_format, scaler, fidelity, dest_acc, tiles=1):
    return get_golden(MulReduceScalarSpec(scaler, fidelity), QUASAR).run(
        [data],
        in_format,
        DataFormat.Float32 if dest_acc else in_format,
        dest_acc=dest_acc,
        layout=FoldLayout(tiles),
    )


@pytest.mark.parametrize("dest_acc", [False, True])
def test_mul_reduce_scalar_sums_every_tile_into_datum_0(dest_acc):
    """Two tiles of ones sum to 2048, exact in a Float16_b Dest too."""
    out = _mul_reduce_scalar(
        torch.ones(2 * TILE, dtype=torch.bfloat16),
        DataFormat.Float16_b,
        1.0,
        MathFidelity.LoFi,
        dest_acc,
        tiles=2,
    )
    assert out[0].item() == 2048.0


@pytest.mark.parametrize(
    "fidelity, expected",
    [(MathFidelity.LoFi, 1.0), (MathFidelity.HiFi4, 1.0 + 14 * 2.0**-10)],
    ids=lambda v: v.name if isinstance(v, MathFidelity) else None,
)
def test_mul_reduce_scalar_scales_in_both_pools_at_the_fidelity(fidelity, expected):
    """One datum of 1 scaled twice by 1 + 7 * 2**-10. LoFi drops the scaler's
    low SrcB bits, and HiFi4 keeps them, which a Float16 Dest rounds to
    1 + 14 * 2**-10."""
    data = torch.zeros(TILE, dtype=torch.float16)
    data[0] = 1.0
    out = _mul_reduce_scalar(
        data, DataFormat.Float16, 1.0 + 7 * 2.0**-10, fidelity, False
    )
    assert out[0].item() == expected


def test_mul_reduce_scalar_refuses_a_scaler_the_dest_does_not_hold():
    with pytest.raises(
        ValueError, match="not exact"
    ):  # allow-pytest.raises: host-only test
        _mul_reduce_scalar(
            torch.ones(TILE, dtype=torch.bfloat16),
            DataFormat.Float16_b,
            1.0 + 2.0**-12,
            MathFidelity.LoFi,
            False,
        )


def test_mul_reduce_scalar_folds_every_tile_into_one_output():
    with pytest.raises(
        ValueError, match="FoldLayout"
    ):  # allow-pytest.raises: host-only test
        _mul_reduce_scalar(
            torch.ones(2 * TILE, dtype=torch.bfloat16),
            DataFormat.Float16_b,
            1.0,
            MathFidelity.LoFi,
            False,
        )


def test_welfords_two_pass_width_shard_reports_the_shifted_statistics():
    """Shards of two tiles and one, the last cut to 20 rows. The mean is of
    the samples less row 0, which the kernel never adds back."""
    generator = torch.Generator().manual_seed(13)
    rows = torch.rand(160, 32, generator=generator, dtype=torch.float64) * 4 + 8
    rows = rows.float().double()
    op = WelfordsTwoPass(
        mode=TwoPassMode.WIDTH_SHARD,
        shard_tiles=(2, 1),
        last_tile_rows=range(20),
        final_dst=3,
    )
    out = _welfords(op, rows.clone(), DataFormat.Float32, SfpuModel.Simplified)
    folded = rows[:84] - rows[0]
    mean = folded.mean(dim=0)
    m2 = ((folded - mean) ** 2).sum(dim=0)
    assert torch.equal(out[3, 0], mean.float().double())
    assert torch.equal(out[4, 0], m2.float().double())
    assert not out[3:, 1:4].any()
    assert torch.equal(out[:3].reshape(96, 32), rows[:96])


@pytest.mark.parametrize(
    "shard_tiles, rows, match",
    [
        ((), range(32), "needs it"),
        ((2,), range(32), "two or more"),
        ((1, 0), range(32), "two or more"),
        ((1, 1), range(4, 20), "from row 0"),
    ],
)
def test_welfords_two_pass_width_shard_refuses_a_bad_split(shard_tiles, rows, match):
    with pytest.raises(ValueError, match=match):  # allow-pytest.raises: host-only test
        WelfordsTwoPass(
            mode=TwoPassMode.WIDTH_SHARD, shard_tiles=shard_tiles, last_tile_rows=rows
        )
