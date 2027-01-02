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
    WORMHOLE,
    Chain,
    DataCopyGolden,
    DataCopySpec,
    EltwiseBinaryGolden,
    EltwiseBinaryReuseDestGolden,
    FoldLayout,
    Golden,
    In,
    MatmulGolden,
    MatmulLayout,
    MatmulSpec,
    Op,
    OpConfig,
    Out,
    Registers,
    ReuseDestLayout,
    get_golden,
    profile_for,
)
from helpers.llk_params import (
    DestAccumulation,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    Transpose,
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
    "fidelity, fmt, tile_rows_A",
    [
        (MathFidelity.HiFi4, DataFormat.Float16_b, 32),
        (MathFidelity.LoFi, DataFormat.Float16_b, 32),
        (MathFidelity.HiFi2, DataFormat.Float32, 32),
        (MathFidelity.HiFi4, DataFormat.Float16_b, 8),
    ],
    ids=["hifi4", "lofi", "fp32", "tiny"],
)
def test_matmul_every_tile_at_once_matches_a_tile_at_a_time(
    monkeypatch, fidelity, fmt, tile_rows_A
):
    """Output tiles are independent, so one step on all of them gives what a
    step per tile does, K tile by K tile."""
    layout = MatmulLayout(
        rt_dim=2,
        ct_dim=3,
        kt_dim=2,
        tile_dims_A=(tile_rows_A, 32),
    )
    generator = torch.Generator().manual_seed(37)
    a = torch.rand(4 * tile_rows_A * 32, generator=generator) * 4 - 2
    b = torch.rand(6 * TILE, generator=generator) * 4 - 2
    golden = get_golden(MatmulSpec(fidelity), QUASAR)

    def run():
        return golden.run(
            [a.to(format_dict[fmt]), b.to(format_dict[fmt])],
            fmt,
            fmt,
            dest_acc=fmt.is_32_bit(),
            layout=layout,
            dense_layout=tile_rows_A != 32,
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


def test_matmul_takes_its_tile_shape_from_the_layout_not_num_faces():
    """A partial tile set through num_faces would leave A, B and the output
    with one shape between them, which only a square tile has."""
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="takes its tile shapes from MatmulLayout"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            [torch.ones(512)] * 2,
            DataFormat.Float16_b,
            DataFormat.Float16_b,
            num_faces=2,
        )


def test_matmul_layout_refuses_tiles_whose_inner_dimensions_differ():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="has 32 columns but a B tile of .16, 16. has 16 rows"
    ):  # allow-pytest.raises: host-only test
        MatmulLayout(tile_dims_A=(8, 32), tile_dims_B=(16, 16))


def _tilize_grid(matrix, tile=(32, 32)):
    """A logical matrix as row-major tiles, the order the kernel indexes."""
    return tilize_block(
        matrix.reshape(-1).float(),
        stimuli_format=DataFormat.Float32,
        dimensions=list(matrix.shape),
        tile_dimensions=list(tile),
    ).flatten()


def _untilize_grid(values, rows, cols, tile=(32, 32)):
    if tile[0] < 16 and tile[1] == 16:
        # One face, so the tile is row-major. The helpers refuse this shape.
        tile_rows, tile_cols = tile
        return (
            values.float()
            .reshape(rows // tile_rows, cols // tile_cols, tile_rows, tile_cols)
            .permute(0, 2, 1, 3)
            .reshape(rows, cols)
        )
    return untilize_block(
        values.float(),
        stimuli_format=DataFormat.Float32,
        dimensions=[rows, cols],
        tile_dimensions=list(tile),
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


@pytest.mark.parametrize(
    "tile_A, tile_B",
    [
        ((1, 32), (32, 16)),
        ((8, 32), (32, 32)),
        ((16, 32), (32, 16)),
        ((16, 16), (16, 16)),
        ((32, 32), (32, 16)),
        ((32, 16), (16, 32)),
    ],
)
def test_a_tiny_tile_integer_matmul_is_exact(tile_A, tile_B):
    """Partial tiles, each operand its own shape, still give the exact product.

    The output tile is ``tile_A[0] x tile_B[1]``, a shape neither operand has
    in most of these, so reading or packing it with an operand's geometry
    fails. A 2x3x2 grid, so a tile stride taken from the wrong shape shows."""
    torch.manual_seed(0)
    rt, ct, kt = 2, 3, 2
    tile_out = (tile_A[0], tile_B[1])
    a = torch.randint(-127, 128, (rt * tile_A[0], kt * tile_A[1])).float()
    b = torch.randint(-127, 128, (kt * tile_B[0], ct * tile_B[1])).float()
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    layout = MatmulLayout(
        rt_dim=rt, ct_dim=ct, kt_dim=kt, tile_dims_A=tile_A, tile_dims_B=tile_B
    )
    images = golden.pack_stimuli(
        [_tilize_grid(a, tile_A), _tilize_grid(b, tile_B)],
        DataFormat.Int8,
        layout=layout,
    )
    out = golden.run(
        images, DataFormat.Int8, DataFormat.Int32, layout=layout, dest_acc=True
    )
    rows, cols = rt * tile_out[0], ct * tile_out[1]
    assert torch.equal(_untilize_grid(out.flatten(), rows, cols, tile_out), a @ b)


@pytest.mark.parametrize("dest_acc", [False, True])
def test_an_mx_input_matmul_is_the_float16_b_matmul_of_its_decoded_values(dest_acc):
    """On Quasar an MX input unpacks to Float16_b, so past the unpack the
    matmul is the Float16_b one, Dest format included. The MX encoding only
    decides which values reach the registers."""
    torch.manual_seed(0)
    rt, ct, kt = 1, 2, 2
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    layout = MatmulLayout(rt_dim=rt, ct_dim=ct, kt_dim=kt)
    a = torch.rand(rt * kt * 1024)
    b = torch.rand(kt * ct * 1024)
    images = golden.pack_stimuli([a, b], DataFormat.MxInt8)
    decoded = [
        golden.blocks.unpack_from_l1(image, DataFormat.MxInt8) for image in images
    ]
    results = {}
    for in_format, operands in (
        (DataFormat.MxInt8, images),
        (DataFormat.Float16_b, decoded),
    ):
        out = golden.run(
            operands,
            in_format,
            DataFormat.Float16_b,
            layout=layout,
            dest_acc=dest_acc,
        )
        results[in_format] = (out, golden.last_dest_format)
    mx_out, mx_dest = results[DataFormat.MxInt8]
    bf_out, bf_dest = results[DataFormat.Float16_b]
    assert mx_dest == bf_dest
    assert torch.equal(mx_out, bf_out)
    # The decoded values really are on the MxInt8 lattice, not the inputs.
    assert not torch.equal(decoded[0].float(), a)


def _mxfp4_2x_operands(golden, rows, inner, cols):
    """MxFp4 L1 images of a ``rows x inner`` A and ``inner x cols`` B, and
    their decoded values as logical float64 matrices."""
    a = torch.rand(rows, inner) * 2 - 1
    b = torch.rand(inner, cols) * 2 - 1
    layout = MatmulLayout(rt_dim=rows // 32, ct_dim=cols // 32, kt_dim=inner // 32)
    images = golden.pack_stimuli(
        [_tilize_grid(a), _tilize_grid(b)], DataFormat.MxFp4, layout=layout
    )
    decoded = [
        _untilize_grid(
            golden.blocks.unpack_from_l1(image, DataFormat.MxFp4).double().flatten(),
            *shape,
        ).double()
        for image, shape in zip(images, [(rows, inner), (inner, cols)])
    ]
    return layout, images, decoded


@pytest.mark.parametrize(
    "hint, family, dtype",
    [
        (DataFormat.MxFp4_2x_A, DataFormat.Float16, torch.float16),
        (DataFormat.MxFp4_2x_B, DataFormat.Float16_b, torch.bfloat16),
    ],
)
def test_an_mxfp4_2x_matmul_rounds_once_per_k_tile_in_its_family(hint, family, dtype):
    """One 2x MVMUL covers the whole 32-wide K, so each K tile is one exact
    sum rounded once into the hint's family, the Dest format too."""
    torch.manual_seed(0)
    golden = get_golden(
        MatmulSpec(MathFidelity.LoFi, register_format_hint=hint), QUASAR
    )
    layout, images, (a, b) = _mxfp4_2x_operands(golden, 32, 64, 64)
    out = golden.run(images, DataFormat.MxFp4, family, layout=layout, dest_acc=False)
    assert golden.last_dest_format == family
    expected = (a[:, :32] @ b[:32]).to(dtype).double()
    expected = (expected + a[:, 32:] @ b[32:]).to(dtype).double()
    got = _untilize_grid(out.flatten(), 32, 64).double()
    assert torch.equal(got, expected)


def test_mxfp4_2x_b_differs_from_the_two_pass_k_walk():
    """Float16_b is narrow enough that rounding after each 16-wide K face
    shows, so the single 32-wide pass is observable."""
    torch.manual_seed(0)
    hint = DataFormat.MxFp4_2x_B
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR, register_format_hint=hint)
    layout, images, (a, b) = _mxfp4_2x_operands(golden, 32, 32, 64)
    out = golden.run(images, DataFormat.MxFp4, DataFormat.Float16_b, layout=layout)
    two_pass = (a[:, :16] @ b[:16]).to(torch.bfloat16).double()
    two_pass = (two_pass + a[:, 16:] @ b[16:]).to(torch.bfloat16).double()
    got = _untilize_grid(out.flatten(), 32, 64).double()
    assert not torch.equal(got, two_pass)


def test_mxfp4_2x_a_runs_a_float16_dest_where_plain_mxfp4_runs_float16_b():
    """Without a hint MxFp4 unpacks to Float16_b, and 2x_A keeps 3 more bits."""
    torch.manual_seed(0)
    plain = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    hinted = MatmulGolden(
        MathFidelity.LoFi, arch=QUASAR, register_format_hint=DataFormat.MxFp4_2x_A
    )
    layout, images, _ = _mxfp4_2x_operands(plain, 32, 64, 32)
    outs = {}
    for golden in (plain, hinted):
        out = golden.run(images, DataFormat.MxFp4, DataFormat.Float16, layout=layout)
        outs[golden.last_dest_format] = out
    assert set(outs) == {DataFormat.Float16, DataFormat.Float16_b}
    assert not torch.equal(outs[DataFormat.Float16], outs[DataFormat.Float16_b])


def test_mxfp4_2x_refuses_what_the_2x_path_cannot_run():
    hint = DataFormat.MxFp4_2x_A
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="models the register formats"
    ):  # allow-pytest.raises: host-only test
        MatmulGolden(arch=QUASAR, register_format_hint=DataFormat.UInt8_2x)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="LoFi only"
    ):  # allow-pytest.raises: host-only test
        MatmulGolden(MathFidelity.HiFi2, arch=QUASAR, register_format_hint=hint)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="cannot transpose"
    ):  # allow-pytest.raises: host-only test
        MatmulGolden(
            MathFidelity.LoFi, Transpose.Yes, arch=QUASAR, register_format_hint=hint
        )
    golden = MatmulGolden(MathFidelity.LoFi, arch=QUASAR, register_format_hint=hint)
    stimuli = [torch.rand(1024), torch.rand(1024)]
    images = golden.pack_stimuli(stimuli, DataFormat.MxFp4)
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="runs a .*Float16 Dest"
    ):  # allow-pytest.raises: host-only test
        golden.run(
            images,
            DataFormat.MxFp4,
            DataFormat.Float16,
            dest_format=DataFormat.Float16_b,
        )
    tiny = MatmulLayout(tile_dims_A=(16, 32), tile_dims_B=(32, 32))
    tiny_images = golden.pack_stimuli(
        [torch.rand(512), torch.rand(1024)], DataFormat.MxFp4, layout=tiny
    )
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="32x32 tiles only"
    ):  # allow-pytest.raises: host-only test
        golden.run(tiny_images, DataFormat.MxFp4, DataFormat.Float16, layout=tiny)


@pytest.mark.parametrize("int4_operand", [0, 1], ids=["Int4_A", "Int4_B"])
@pytest.mark.parametrize("hint", [None, DataFormat.Int8_2x])
def test_an_int8_by_int4_matmul_is_the_exact_integer_matmul(hint, int4_operand):
    """Int8 by Int4, with Int4 on either side. Int4 widens to Int8 in the
    unpacker, so the product is exact in Int32, with or without the 2x register
    format. Operand 0 decides Dest, so Int4 there must drive it as Int8."""
    torch.manual_seed(0)
    rt, ct, kt = 2, 3, 2
    layout = MatmulLayout(rt_dim=rt, ct_dim=ct, kt_dim=kt)
    formats = [DataFormat.Int8, DataFormat.Int8]
    formats[int4_operand] = DataFormat.Int4
    a_max, b_max = (7 if fmt is DataFormat.Int4 else 127 for fmt in formats)
    a = torch.randint(-a_max, a_max + 1, (rt * 32, kt * 32)).float()
    b = torch.randint(-b_max, b_max + 1, (kt * 32, ct * 32)).float()
    golden = get_golden(
        MatmulSpec(MathFidelity.LoFi, register_format_hint=hint), QUASAR
    )
    images = golden.pack_stimuli(
        [_tilize_grid(a), _tilize_grid(b)], formats, layout=layout
    )
    out = golden.run(images, formats, DataFormat.Int32, layout=layout, dest_acc=True)
    assert golden.last_dest_format == DataFormat.Int32
    got = _untilize_grid(out.flatten(), rt * 32, ct * 32)
    assert torch.equal(got, a @ b)


def test_an_int8_2x_matmul_is_the_exact_integer_matmul():
    """Int8_2x lands Int8 in both registers and sums exactly into Int32, so
    the single 32-wide K pass gives the plain Int8 result."""
    torch.manual_seed(0)
    rt, ct, kt = 2, 3, 2
    layout = MatmulLayout(rt_dim=rt, ct_dim=ct, kt_dim=kt)
    a = torch.randint(-127, 128, (rt * 32, kt * 32)).float()
    b = torch.randint(-127, 128, (kt * 32, ct * 32)).float()
    stimuli = [_tilize_grid(a), _tilize_grid(b)]
    plain = MatmulGolden(MathFidelity.LoFi, arch=QUASAR)
    hinted = get_golden(
        MatmulSpec(MathFidelity.LoFi, register_format_hint=DataFormat.Int8_2x),
        QUASAR,
    )
    outs = []
    for golden in (plain, hinted):
        images = golden.pack_stimuli(stimuli, DataFormat.Int8, layout=layout)
        out = golden.run(
            images, DataFormat.Int8, DataFormat.Int32, layout=layout, dest_acc=True
        )
        assert golden.last_dest_format == DataFormat.Int32
        outs.append(out)
    assert hinted.k_face_dim == 32
    assert torch.equal(outs[0], outs[1])
    got = _untilize_grid(outs[1].flatten(), rt * 32, ct * 32)
    assert torch.equal(got, a @ b)


def test_a_transposed_srcA_matmul_transposes_each_b_tile_in_place():
    """The kernel transposes every B tile where it sits, which is not B.T.

    A non-square tile grid, so transposing the tiles' positions as well would
    not even fit, and an exact Int32 Dest, so a wrong element shows."""
    torch.manual_seed(0)
    rt, ct, kt = 2, 3, 4
    a = torch.randint(-127, 128, (rt * 32, kt * 32)).float()
    b = torch.randint(-127, 128, (kt * 32, ct * 32)).float()
    out = MatmulGolden(MathFidelity.LoFi, Transpose.Yes, arch=QUASAR).run(
        [_tilize_grid(a), _tilize_grid(b)],
        DataFormat.Int8,
        DataFormat.Int32,
        layout=MatmulLayout(rt_dim=rt, ct_dim=ct, kt_dim=kt),
        dest_acc=True,
    )
    # (k, row, c, col) -> (k, col, c, row) transposes each tile, not the grid.
    b_tiles_transposed = (
        b.reshape(kt, 32, ct, 32).transpose(1, 3).reshape(kt * 32, ct * 32)
    )
    got = _untilize_grid(out.flatten(), rt * 32, ct * 32)
    assert torch.equal(got, a @ b_tiles_transposed)
    assert not torch.equal(got, a @ b)


def test_a_matmul_spec_takes_a_bool_transpose_as_the_enum():
    """MatmulSpec(fidelity, True) transposes SrcA as Transpose.Yes does."""
    a = torch.arange(1.0, 32 * 32 + 1).reshape(32, 32) % 7 - 3
    b = torch.arange(1.0, 32 * 32 + 1).reshape(32, 32) % 5 - 2
    outs = [
        get_golden(MatmulSpec(MathFidelity.HiFi4, transpose), QUASAR).run(
            [_tilize(a), _tilize(b)],
            DataFormat.Float32,
            DataFormat.Float32,
            dest_acc=True,
        )
        for transpose in (True, Transpose.Yes)
    ]
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(_untilize(outs[0].flatten()), a @ b.T)


def test_matmul_transpose_takes_the_enum_not_its_truthiness():
    """Transpose.No is truthy, so a plain ``if`` would transpose it too."""
    a = torch.arange(1.0, 32 * 32 + 1).reshape(32, 32) % 7 - 3
    b = torch.arange(1.0, 32 * 32 + 1).reshape(32, 32) % 5 - 2
    out = MatmulGolden(MathFidelity.HiFi4, Transpose.No, arch=QUASAR).run(
        [_tilize(a), _tilize(b)],
        DataFormat.Float32,
        DataFormat.Float32,
        dest_acc=True,
    )
    assert torch.equal(_untilize(out.flatten()), a @ b)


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
