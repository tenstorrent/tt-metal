# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Differential guards on the numbers the precision model produces.

No kernel, no device. The per-rule checks in
``test_heavyweight_data_transfer_blocks.py`` spell out the value each rule
should give. These do the other half and check the model against code that is
already the authority. That catches a model which agrees with itself but is
wrong about the bytes the device receives.
"""

import ml_dtypes
import numpy as np
import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.data_transfer_blocks.storage import (
    DEST_MANTISSA_BITS,
    L1_MANTISSA_BITS,
    L1_MIN_NORMAL_EXP,
    flush_output_subnormals,
    mantissa_ties,
    pack_early_round,
    round_to_block_lattice,
    to_dest_storage,
    truncate_to_l1_lattice,
)
from helpers.golden_generator.heavyweight.data_transfer_blocks.units.fidelity import (
    min_normal_exponent,
    pre_carry_dead_lanes,
)
from helpers.golden_generator.heavyweight.operations.pipelines.matmul import (
    K_FACE_DIM,
    face_order_permutation,
    k_face_indices,
    k_faces,
)
from helpers.llk_params import format_dict
from helpers.pack import pack_bfp2_b, pack_bfp4_b, pack_bfp8_b, pack_fp8_e4m3
from helpers.tile_constants import SUPPORTED_TILE_SIZES
from helpers.tilize_untilize import untilize_block
from helpers.unpack import (
    unpack_bfp2_b,
    unpack_bfp4_b,
    unpack_bfp8_b,
    unpack_fp8_e4m3,
)

FP32_MAX = torch.finfo(torch.float32).max
TILE = 1024

#: Each architecture's block-float codec pair, by the magnitude width
#: :func:`round_to_block_lattice` takes.
BLOCK_CODECS = {
    7: (DataFormat.Bfp8_b, pack_bfp8_b, unpack_bfp8_b),
    3: (DataFormat.Bfp4_b, pack_bfp4_b, unpack_bfp4_b),
    1: (DataFormat.Bfp2_b, pack_bfp2_b, unpack_bfp2_b),
}


def _distribution(name: str, seed: int = 5) -> torch.Tensor:
    """One tile of finite float32, shaped to stress a different part of a lattice.

    Infinities are left out on purpose. A block float takes its shared exponent
    from the block's largest magnitude, so a single infinity turns every other
    datum in that block into garbage and the two sides disagree about nothing
    useful.
    """
    g = torch.Generator().manual_seed(seed)
    values = {
        "normal": lambda: torch.randn(TILE, generator=g) * 8,
        "wide_exponent": lambda: torch.randn(TILE, generator=g)
        * torch.exp2(torch.randint(-60, 60, (TILE,), generator=g).float()),
        "near_fp32_max": lambda: torch.randn(TILE, generator=g).sign()
        * torch.rand(TILE, generator=g)
        * FP32_MAX,
        "subnormal": lambda: torch.rand(TILE, generator=g) * 1e-38,
        "with_zeros": lambda: torch.randn(TILE, generator=g)
        * 4
        * (torch.rand(TILE, generator=g) > 0.5),
        "exact_powers": lambda: torch.exp2(
            torch.randint(-40, 40, (TILE,), generator=g).float()
        )
        * torch.randn(TILE, generator=g).sign(),
    }[name]()
    return values.clamp(-FP32_MAX, FP32_MAX).to(torch.float32)


DISTRIBUTIONS = [
    "normal",
    "wide_exponent",
    "near_fp32_max",
    "subnormal",
    "with_zeros",
    "exact_powers",
]


# ---------------------------------------------------------------------------
# Block floats, against the codec that writes the device's stimuli


@pytest.mark.parametrize(
    "magnitude_bits", sorted(BLOCK_CODECS), ids=lambda b: f"{b}bit"
)
@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_the_block_lattice_matches_a_pack_unpack_round_trip(
    magnitude_bits, distribution
):
    """The model's lattice is the one the device's own stimuli land on.

    ``round_to_block_lattice`` and ``pack_bfp*_b`` are the same quantization by
    two routes. Checking each against written-out values would not catch them
    drifting apart, since both could still match the constants while
    disagreeing with each other.
    """
    _, pack, unpack = BLOCK_CODECS[magnitude_bits]
    values = _distribution(distribution)
    model = round_to_block_lattice(values, magnitude_bits)
    round_trip = torch.as_tensor(unpack(pack(values)), dtype=torch.float32)
    differing = int((model != round_trip).sum())
    assert differing == 0, (
        f"{differing} of {values.numel()} datums land on a different value than "
        f"the codec the harness packs stimuli with, so the golden would judge "
        f"the device against bytes it never saw"
    )


def test_a_block_that_is_not_whole_is_refused_rather_than_reshaped():
    """A partial block has no shared exponent, so there is nothing to round to."""
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="not a whole number of blocks"
    ):  # allow-pytest.raises: host-only test
        round_to_block_lattice(torch.ones(17), 7)


def test_an_unmodelled_block_width_names_the_ones_that_exist():
    with pytest.raises(  # allow-pytest.raises: host-only test
        ValueError, match="no block-float codec"
    ):  # allow-pytest.raises: host-only test
        round_to_block_lattice(torch.ones(16), 5)


# ---------------------------------------------------------------------------
# The L1 lattice, against what the format can actually hold


@pytest.mark.parametrize(
    "l1_format", sorted(L1_MANTISSA_BITS, key=lambda f: f.name), ids=lambda f: f.name
)
@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_the_l1_lattice_truncates_onto_a_value_the_format_holds(
    l1_format, distribution
):
    """Truncation moves toward zero and lands on the format's grid.

    The grid is read off the bits, not by truncating twice, which a rule that
    keeps one bit too many would survive. Spacing only, so it never clamps,
    but moving toward zero can still pull an out-of-range datum back onto the
    maximum. :func:`test_the_l1_lattice_hands_e4m3_range_to_the_codec_only_above_the_next_step`
    pins where that stops.
    """
    keep = L1_MANTISSA_BITS[l1_format]
    values = _distribution(distribution)
    out = truncate_to_l1_lattice(values, l1_format)
    assert out is not None
    assert torch.all(out.abs() <= values.abs()), "truncation grew a magnitude"
    assert torch.all(torch.sign(out) == torch.sign(values) * (out != 0))

    dropped = (1 << (23 - keep)) - 1
    on_grid = (out.to(torch.float32).view(torch.int32) & dropped) == 0
    min_exp = L1_MIN_NORMAL_EXP.get(l1_format)
    if min_exp is not None:
        # Subnormals step by a fixed amount, so they sit on multiples of the
        # step rather than on a mantissa width.
        step = 2.0 ** (min_exp - keep)
        subnormal = out.abs() < 2.0**min_exp
        quotient = out[subnormal].abs() / step
        assert torch.equal(quotient, torch.round(quotient)), (
            f"a subnormal is not a whole number of {step} steps, so it holds "
            f"more precision than {l1_format.name} has there"
        )
        on_grid |= subnormal
    assert torch.all(on_grid), (
        f"{int((~on_grid).sum())} datums keep more than {l1_format.name}'s "
        f"{keep} mantissa bits"
    )


def test_an_mx_or_block_format_has_no_l1_lattice_here():
    """They quantize through their own codecs, so this returns None instead of
    a value that would look authoritative."""
    for l1_format in (DataFormat.Bfp8_b, DataFormat.MxFp8R):
        assert truncate_to_l1_lattice(torch.ones(16), l1_format) is None


# ---------------------------------------------------------------------------
# The packer's early round, against torch's cast and its three documented
# departures from it


#: The distributions that land datums inside a 16-bit normal range.
#: ``subnormal`` and ``near_fp32_max`` sit entirely outside it, where a cast
#: says nothing about this function. The three departure tests below cover them.
IN_RANGE_DISTRIBUTIONS = ["normal", "wide_exponent", "with_zeros", "exact_powers"]


@pytest.mark.parametrize(
    "keep_bits, dtype",
    [(10, torch.float16), (7, torch.bfloat16)],
    ids=["10bit", "7bit"],
)
@pytest.mark.parametrize("distribution", IN_RANGE_DISTRIBUTIONS)
def test_the_early_round_is_torch_s_cast_away_from_its_three_departures(
    keep_bits, dtype, distribution
):
    """Off a tie, a denormal and a non-finite, it is plain round-to-nearest.

    Those three are the documented departures, so torch's cast is the authority
    everywhere else. Restricted to `dtype`'s normal range, because outside it
    the model trims a mantissa while the cast switches grids, which makes them
    answer different questions rather than disagree.
    """
    values = _distribution(distribution)
    reference = values.to(dtype).to(torch.float32)
    ordinary = (
        torch.isfinite(values)
        & ~mantissa_ties(values, keep_bits)
        & (values.abs() >= torch.finfo(dtype).smallest_normal)
        & (values.abs() <= torch.finfo(dtype).max)
    )
    assert int(ordinary.sum()), "the mask left nothing to compare"
    model = pack_early_round(values, keep_bits)
    assert torch.equal(model[ordinary], reference[ordinary])


def test_an_exact_tie_rounds_away_from_zero_where_torch_rounds_to_even():
    """The first documented departure. 1 + 2**-8 is an exact tie at 7 bits with
    an even kept bit, so the two modes land on different values."""
    values = torch.tensor([1 + 2**-8, -(1 + 2**-8)])
    assert torch.equal(
        pack_early_round(values, 7), torch.tensor([1 + 2**-7, -(1 + 2**-7)])
    )
    assert torch.equal(
        values.to(torch.bfloat16).to(torch.float32), torch.tensor([1.0, -1.0])
    )


def test_a_denormal_that_rounds_up_lands_on_the_smallest_normal():
    """The second departure. The flush happens after the round, so rounding up
    across the boundary is kept rather than zeroed."""
    smallest = torch.finfo(torch.float32).smallest_normal
    keep_bits = 7
    half = 1 << (23 - keep_bits - 1)
    bits = int(torch.tensor(smallest).view(torch.int32)) - half
    values = torch.tensor([bits], dtype=torch.int32).view(torch.float32)
    assert float(values[0]) < smallest, "the fixture is not below the boundary"
    assert float(pack_early_round(values, keep_bits)[0]) == smallest
    # and one that cannot reach the boundary is still flushed
    lower = torch.tensor([smallest / 4])
    assert float(pack_early_round(lower, keep_bits)[0]) == 0.0


def test_a_nan_comes_out_as_an_infinity_of_the_same_sign():
    """The third departure. Nothing checks the mantissa before comparing
    against the exponent-all-ones pattern, so a NaN reads as an infinity."""
    values = torch.tensor([float("nan"), -float("nan"), float("inf"), -float("inf")])
    out = pack_early_round(values, 7)
    assert torch.equal(torch.isinf(out), torch.ones(4, dtype=torch.bool))
    assert torch.equal(torch.signbit(out), torch.signbit(values))


def test_minus_zero_comes_out_as_plus_zero():
    """The docstring promises this, and a surviving sign bit would reach L1."""
    out = pack_early_round(torch.tensor([-0.0, 0.0]), 7)
    assert not bool(torch.signbit(out).any())


# ---------------------------------------------------------------------------
# Dest storage, against torch's own cast


#: The non-torch side of the cast check. numpy covers float16 natively and
#: ml_dtypes supplies bfloat16, so the reference never runs torch's rounding.
DEST_REFERENCE_DTYPE = {
    DataFormat.Float16: np.float16,
    DataFormat.Float16_b: ml_dtypes.bfloat16,
}


@pytest.mark.parametrize(
    "dest_format",
    [DataFormat.Float16, DataFormat.Float16_b],
    ids=lambda f: f.name,
)
@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_dest_storage_is_an_independent_cast_plus_the_flush(dest_format, distribution):
    """With ties left to IEEE, the flush is the only thing the model adds.

    The two halves carry different weight. Rounding is differential: the
    reference casts through numpy and ml_dtypes, not torch, so neither side
    runs the other's code. The flush is not, since no library reproduces a
    hardware FTZ, so that half only guards against the flush being dropped or
    moved and says nothing about the threshold being right.
    """
    values = _distribution(distribution)
    target = format_dict[dest_format]
    with np.errstate(over="ignore"):
        narrowed = values.numpy().astype(DEST_REFERENCE_DTYPE[dest_format])
    reference = torch.from_numpy(narrowed.astype(np.float32))
    reference = torch.where(
        reference.abs() < torch.finfo(target).smallest_normal,
        torch.zeros_like(reference),
        reference,
    )
    model = to_dest_storage(values, dest_format, ties_away=False).to(torch.float32)
    assert torch.equal(model, reference)


@pytest.mark.parametrize(
    "dest_format", [DataFormat.Float16, DataFormat.Float16_b], ids=lambda f: f.name
)
def test_ties_away_differs_from_ieee_only_on_an_exact_tie(dest_format):
    """The modes have to agree everywhere else, or `ties_away` is narrowing
    values it was never meant to touch.

    The ties are built, not drawn. An exact tie is one float32 mantissa in
    2**(23 - keep), so a random sample this test could afford would contain
    none and the tie half of the claim would never run.
    """
    keep = DEST_MANTISSA_BITS[dest_format]
    drawn = _distribution("normal")
    # Halfway between two kept values, above an even kept bit, which is the
    # only place the two modes are allowed to disagree.
    half = 1 << (23 - keep - 1)
    stride = 1 << (23 - keep)
    raw = drawn[: TILE // 4].to(torch.float32).view(torch.int32)
    built = ((raw & ~(stride - 1)) | half).view(torch.float32)
    values = torch.cat([drawn, built])

    ties = mantissa_ties(values, keep)
    assert int(ties.sum()), "no tie in the sample, so the tie assertion is vacuous"
    assert int((~ties).sum()), "no off-tie datum to compare the modes on"

    even = to_dest_storage(values, dest_format, ties_away=False).to(torch.float32)
    away = to_dest_storage(values, dest_format, ties_away=True).to(torch.float32)
    differ = even != away
    assert torch.all(differ <= ties), "the modes diverged off a tie"
    # A >= comparison is satisfied by equality everywhere, so an inert mode has
    # to fail here rather than pass quietly.
    assert int(differ.sum()), "ties_away moved nothing, so the mode does nothing"
    assert torch.all(
        away[differ].abs() > even[differ].abs()
    ), "a tie rounded toward zero"


def test_mantissa_ties_flags_exactly_the_datums_the_mode_can_move():
    """An odd kept bit rounds up under both modes, so flagging it would report a
    datum as unverified when the rounding mode cannot change it."""
    keep = 7
    drop = 23 - keep
    half = 1 << (drop - 1)
    base = torch.tensor([1.0, 1.0 + 2.0**-keep], dtype=torch.float32)
    raw = base.view(torch.int32)
    # One exact tie above an even kept bit, one above an odd one.
    tied = (raw | half).view(torch.float32)
    flagged = mantissa_ties(tied, keep)
    assert flagged.tolist() == [True, False]
    # Neither neighbour of a tie is a tie.
    off = (
        (raw | (half - 1)).view(torch.float32),
        (raw | (half + 1)).view(torch.float32),
    )
    for values in off:
        assert not mantissa_ties(values, keep).any()
    assert not mantissa_ties(torch.tensor([float("inf"), float("nan")]), keep).any()


# ---------------------------------------------------------------------------
# The FPU's pre-carry flush


def test_the_flush_reads_the_stored_exponents_not_the_product_s():
    """The rule is one binade pessimistic by design.

    The FPU adds the two stored exponents and compares before the mantissa
    product can carry, so a pair whose exact product is normal still flushes.
    Reading the product's own exponent would make the model more accurate than
    the hardware.
    """
    floor_exp = min_normal_exponent(DataFormat.Float16_b)
    # stored exponents -63 and -64 sum to -127, one below the floor, while
    # 1.9 * 1.9 carries the product back up to 2**-126
    a = torch.tensor([1.9 * 2.0**-63])
    b = torch.tensor([1.9 * 2.0**-64])
    product = a * b
    assert float(product[0]) >= torch.finfo(torch.float32).smallest_normal
    assert int(torch.frexp(product)[1]) - 1 >= floor_exp, "the product is not normal"
    assert bool(
        pre_carry_dead_lanes(a, b, floor_exp)[0]
    ), "the product's exponent was read"


def test_the_flush_never_misses_a_product_that_really_is_denormal():
    """Pessimistic means a superset. Any lane whose exact product is denormal
    has to flush, or the model keeps a value the hardware zeroed."""
    floor_exp = min_normal_exponent(DataFormat.Float16_b)
    # scaled so the stored-exponent sum straddles the floor, which gives lanes
    # of both kinds instead of flushing everything
    g = torch.Generator().manual_seed(7)
    a = torch.randn(4096, generator=g) * 2.0**-55
    b = torch.randn(4096, generator=g) * 2.0**-70
    flushed = pre_carry_dead_lanes(a, b, floor_exp)
    exact = a.double() * b.double()
    really_denormal = (exact != 0) & (exact.abs() < 2.0 ** float(floor_exp))
    assert torch.all(flushed[really_denormal]), "a genuinely denormal product survived"
    assert bool(
        (flushed & ~really_denormal).any()
    ), "the rule was not pessimistic at all"


def test_a_non_finite_operand_is_never_flushed():
    """``frexp`` reports exponent 0 for an infinity, which reads as a magnitude
    near 2**-1, so without the guard ``inf * tiny`` would flush to zero."""
    floor_exp = min_normal_exponent(DataFormat.Float16_b)
    tiny = torch.full((4,), 2.0**-120)
    # the control lane is finite and genuinely below the floor, so the test
    # cannot pass by flushing nothing at all
    bad = torch.tensor([float("inf"), -float("inf"), float("nan"), 2.0**-10])
    flushed = pre_carry_dead_lanes(bad, tiny, floor_exp)
    assert not bool(flushed[:3].any()), "a non-finite operand was flushed"
    assert bool(flushed[3]), "the finite control lane should flush"


def test_an_integer_dest_has_no_flush_floor():
    """``min_normal_exponent`` returns None for an integer Dest, which is what
    stops the caller applying a float rule to it."""
    assert min_normal_exponent(DataFormat.Int32) is None
    assert min_normal_exponent(DataFormat.Float16_b) is not None


# ---------------------------------------------------------------------------
# The matmul's face permutation, against the tilize helpers


@pytest.mark.parametrize("dims", SUPPORTED_TILE_SIZES)
@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_the_face_permutation_is_the_tilize_helpers_on_real_data(distribution, dims):
    """The permutation is an index map built from the tile shape. An index map
    can be correct for the integers that built it and still be applied
    wrongly, so this applies it to real values and compares against the
    helpers, for every tile shape they take."""
    values = _distribution(distribution)[: dims[0] * dims[1]]
    to_logical, to_face_order = face_order_permutation(dims)
    expected = untilize_block(
        values,
        stimuli_format=DataFormat.Float32,
        dimensions=list(dims),
        tile_dimensions=list(dims),
    ).flatten()
    assert torch.equal(values[to_logical], expected)
    assert torch.equal(values[to_logical][to_face_order], values)


@pytest.mark.parametrize(
    "dims_A, dims_B",
    [
        ((32, 32), (32, 32)),
        ((16, 16), (16, 16)),
        ((32, 16), (16, 32)),
        ((1, 32), (32, 16)),
        ((8, 32), (32, 32)),
        ((32, 32), (32, 16)),
    ],
)
def test_the_k_face_windows_cover_the_tile_exactly_once(dims_A, dims_B):
    """Each MVMUL takes a 16-wide window of A's columns and the matching
    16-tall window of B's rows. Together the K faces have to be the whole of
    both tiles, with nothing read twice, or a product silently drops or
    double-counts an inner term."""
    seen_a, seen_b = [], []
    for k_face in range(k_faces(dims_A)):
        a_index, b_index = k_face_indices(dims_A, dims_B, k_face)
        assert a_index.shape == (dims_A[0], K_FACE_DIM)
        assert b_index.shape == (K_FACE_DIM, dims_B[1])
        seen_a.append(a_index.flatten())
        seen_b.append(b_index.flatten())
    for seen, dims in ((torch.cat(seen_a), dims_A), (torch.cat(seen_b), dims_B)):
        assert torch.equal(seen.sort().values, torch.arange(dims[0] * dims[1]))


# ---------------------------------------------------------------------------
# The output flush, which the packers leave to the end of a run


def test_a_block_at_the_floor_returns_zero_where_dest_held_zero():
    """The block codec rounds a zero datum up to the smallest magnitude its
    shared exponent can hold, so without the output flush a run reports ~5.9e-39
    on a lane the device reads as 0."""
    tiny = torch.finfo(torch.bfloat16).smallest_normal
    values = torch.randn(16, generator=torch.Generator().manual_seed(7)) * 2.0**-125
    held = to_dest_storage(values, DataFormat.Float16_b, ties_away=False).to(
        torch.float32
    )
    assert not bool(((held != 0) & (held.abs() < tiny)).any()), "Dest kept a denormal"
    quantized = round_to_block_lattice(held, 7)
    assert int(((held == 0) & (quantized != 0)).sum()), (
        "this block no longer lifts a zero off the floor, so the test has "
        "stopped exercising the flush"
    )
    flushed = flush_output_subnormals(quantized, DataFormat.Bfp8_b)
    assert not int(((held == 0) & (flushed != 0)).sum())


@pytest.mark.parametrize(
    "out_format, threshold",
    [
        (DataFormat.Float32, float(torch.finfo(torch.float32).tiny)),
        (DataFormat.Float16_b, float(torch.finfo(torch.bfloat16).tiny)),
        (DataFormat.Float16, 2.0**-24),
        (DataFormat.Bfp8_b, 1e-37),
    ],
    ids=lambda v: v.name if isinstance(v, DataFormat) else "",
)
def test_the_output_flush_keeps_the_existing_golden_s_floors(out_format, threshold):
    """Copied from the existing golden rather than imported, so the two can
    drift. Float16's floor is its smallest subnormal and not its smallest
    normal, which is the entry most likely to be 'corrected' by mistake."""
    just_under = torch.tensor([threshold * 0.99, -threshold * 0.99])
    just_over = torch.tensor([threshold * 1.01, -threshold * 1.01])
    assert torch.equal(
        flush_output_subnormals(just_under, out_format), torch.zeros(2)
    ), f"{out_format.name} kept a value below {threshold}"
    assert torch.equal(flush_output_subnormals(just_over, out_format), just_over)


def test_the_output_flush_leaves_integers_alone():
    """Integers have no subnormals, so the exemption is not about the floor.

    It is about the float32 round trip the flush would otherwise put them
    through, which cannot hold an Int32 above 2**24 exactly.
    """
    values = torch.tensor([0, 1, -1, 2**24 + 1, 2**30 + 1], dtype=torch.int32)
    assert not torch.equal(
        values.float().to(torch.int32), values
    ), "pick a value float32 cannot hold, or this passes either way"
    assert torch.equal(flush_output_subnormals(values, DataFormat.Int32), values)


#: e4m3 holds 448 at most, and its steps up there are 32 wide, so round to
#: nearest sends everything up to 448 + 16 back down to 448.
E4M3_MAX_FINITE = 448.0
E4M3_OVERFLOW_ABOVE = 464.0
#: The first lattice point past the maximum. Truncation toward zero cannot
#: reach past it, so below it no datum stays out of range.
E4M3_NEXT_LATTICE_STEP = 480.0


def test_the_e4m3_codec_overflows_rather_than_saturating():
    """What the packer does past the format's maximum.
    :func:`truncate_to_l1_lattice` leaves that to the codec and does not model
    it.

    The answer is NaN, not the largest finite value, so a Blackhole pack of an
    out-of-range datum puts NaN in L1. Whether the device agrees is unverified.
    This pins the model's side so a change shows up here, not as a silent NaN.
    """
    values = torch.tensor(
        [
            E4M3_MAX_FINITE,
            E4M3_OVERFLOW_ABOVE,
            torch.nextafter(
                torch.tensor(E4M3_OVERFLOW_ABOVE), torch.tensor(float("inf"))
            ).item(),
            1e30,
        ]
    )
    out = torch.tensor(unpack_fp8_e4m3(list(pack_fp8_e4m3(values))))[: values.numel()]
    assert out[0].item() == E4M3_MAX_FINITE
    assert out[1].item() == E4M3_MAX_FINITE, "the boundary itself rounds down"
    assert torch.isnan(out[2]), "just past the boundary has to overflow"
    assert torch.isnan(out[3])


def test_the_l1_lattice_hands_e4m3_range_to_the_codec_only_above_the_next_step():
    """Truncation is spacing only, but spacing still decides range below 480.

    Everything in (448, 480) truncates onto 448, so on a truncating packer the
    codec sees it already in range and never overflows. From 480 up the value
    survives and the codec decides. Named to match its partner above so the
    split is findable from either side.
    """
    below = torch.tensor([E4M3_MAX_FINITE + 0.25, 470.0, -470.0])
    out = truncate_to_l1_lattice(below, DataFormat.Fp8_e4m3)
    assert out is not None
    assert torch.all(out.abs() == E4M3_MAX_FINITE), (
        f"a datum between {E4M3_MAX_FINITE} and {E4M3_NEXT_LATTICE_STEP} no "
        f"longer truncates onto the maximum, so the range split described "
        f"here and in storage.py is stale"
    )

    values = torch.tensor([E4M3_NEXT_LATTICE_STEP, 1e30, -1e30])
    out = truncate_to_l1_lattice(values, DataFormat.Fp8_e4m3)
    assert out is not None
    assert torch.all(out.abs() > E4M3_MAX_FINITE), (
        "truncate_to_l1_lattice has started clamping, so the codec is no "
        "longer the only thing deciding range and the docstrings are stale"
    )
