# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Differential guards on the numbers the precision model produces.

No kernel, no device. The per-rule checks in
``test_heavyweight_data_transfer_blocks.py`` write out the value each rule
should give. These do the other half: they check the model against the code
that is already the authority, which catches a model that is self-consistently
wrong about the bytes the device actually receives.
"""

import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generator.heavyweight.data_transfer_blocks.storage import (
    DEST_MANTISSA_BITS,
    L1_MANTISSA_BITS,
    mantissa_ties,
    round_to_block_lattice,
    to_dest_storage,
    truncate_to_l1_lattice,
)
from helpers.golden_generator.heavyweight.operations.pipelines.matmul import (
    K_FACE_DIM,
    K_FACES,
    TILE_DIM,
    face_order_permutation,
    k_face_indices,
    tilize_kwargs,
)
from helpers.llk_params import format_dict
from helpers.pack import pack_bfp2_b, pack_bfp4_b, pack_bfp8_b
from helpers.tilize_untilize import untilize_block
from helpers.unpack import unpack_bfp2_b, unpack_bfp4_b, unpack_bfp8_b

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

    Infinities are kept out deliberately: a block float derives its shared
    exponent from the block's largest magnitude, so one infinity makes every
    other datum in the block meaningless and the two sides disagree about
    garbage.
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

    ``round_to_block_lattice`` and ``pack_bfp*_b`` are meant to be the same
    quantization reached by two routes. Checking the model against written-out
    values cannot see them drift apart, because both sides would still agree
    with the constants while disagreeing with each other.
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
    """Two properties, neither of which needs a table of expected values.

    Truncation never grows a magnitude, and what comes out is already on the
    format's lattice, so casting it to the format and back changes nothing.
    A rule that rounded, or that kept a bit too many, breaks one or the other.
    """
    values = _distribution(distribution)
    out = truncate_to_l1_lattice(values, l1_format)
    assert out is not None
    assert torch.all(out.abs() <= values.abs()), "truncation grew a magnitude"
    assert torch.all(torch.sign(out) == torch.sign(values) * (out != 0))
    assert torch.equal(truncate_to_l1_lattice(out, l1_format), out), (
        "a second truncation moved the value, so the first did not land on the "
        f"{l1_format.name} lattice"
    )


def test_an_mx_or_block_format_has_no_l1_lattice_here():
    """They quantize through their own codecs, so this returns None rather than
    a value that looks authoritative."""
    for l1_format in (DataFormat.Bfp8_b, DataFormat.MxFp8R):
        assert truncate_to_l1_lattice(torch.ones(16), l1_format) is None


# ---------------------------------------------------------------------------
# Dest storage, against torch's own cast


@pytest.mark.parametrize(
    "dest_format",
    [DataFormat.Float16, DataFormat.Float16_b],
    ids=lambda f: f.name,
)
@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_dest_storage_is_torch_s_cast_plus_the_flush(dest_format, distribution):
    """With ties left to IEEE, the only thing the model adds is the flush.

    So the reference is torch's own cast with the subnormals zeroed, written
    here rather than imported, and any extra narrowing shows up as a mismatch.
    """
    values = _distribution(distribution)
    target = format_dict[dest_format]
    reference = values.to(target).to(torch.float32)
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
    """The two modes have to agree everywhere else, or `ties_away` is narrowing
    values it was never meant to touch."""
    keep = DEST_MANTISSA_BITS[dest_format]
    values = _distribution("normal")
    ties = mantissa_ties(values, keep)
    even = to_dest_storage(values, dest_format, ties_away=False).to(torch.float32)
    away = to_dest_storage(values, dest_format, ties_away=True).to(torch.float32)
    assert torch.equal(even[~ties], away[~ties]), "the modes diverged off a tie"
    assert torch.all(away[ties].abs() >= even[ties].abs()), "a tie rounded toward zero"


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
# The matmul's face permutation, against the tilize helpers


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
def test_the_face_permutation_is_the_tilize_helpers_on_real_data(distribution):
    """The permutation is captured once by running an ``arange`` through the
    helpers. That makes it an index map, and an index map can be right for the
    integers that built it and wrong for the way it is applied, so apply it to
    values and compare against the helpers themselves."""
    values = _distribution(distribution)
    to_logical, to_face_order = face_order_permutation()
    expected = untilize_block(
        values, stimuli_format=DataFormat.Float32, **tilize_kwargs()
    ).flatten()
    assert torch.equal(values[to_logical], expected)
    assert torch.equal(values[to_logical][to_face_order], values)


def test_the_k_face_windows_cover_the_tile_exactly_once():
    """Each MVMUL takes a 32x16 window of one operand and a 16x32 window of the
    other. Together the K faces have to be the whole tile, with nothing read
    twice, or a product silently drops or double-counts an inner term."""
    seen_b, seen_a = [], []
    for k_face in range(K_FACES):
        b_index, a_index = k_face_indices(k_face)
        assert b_index.shape == (TILE_DIM, K_FACE_DIM)
        assert a_index.shape == (K_FACE_DIM, TILE_DIM)
        seen_b.append(b_index.flatten())
        seen_a.append(a_index.flatten())
    for seen in (torch.cat(seen_b), torch.cat(seen_a)):
        assert torch.equal(seen.sort().values, torch.arange(TILE_DIM * TILE_DIM))
