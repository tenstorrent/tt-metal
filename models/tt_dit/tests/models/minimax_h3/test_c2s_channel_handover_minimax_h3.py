# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only gate for the per-channel hand-over of the C2S experiment (``pipelines/minimax_h3/
c2s_channel_handover.py``). No device, no ttnn.

What is pinned:

* the request field ``handover["channel"]``: defaults, every key, what is refused;
* the tables file: the clip mean, clips left out, slopes, and the per-cell law for a grid that was not measured;
* one operator per grid change and kind: ``match`` / ``match_radial`` / ``slope`` are the library's gains on the
  clip-mean maps, ``none`` is SPEED's expansion; the top lines dropped or moved; ``power`` and ``flat_cut``;
  the token lattice with its gains;
* the re-grid function of the pipeline (``make_coupled_expand_clean``): with kind ``none`` it is the coupled
  expansion bit for bit; with any gain the noise of the new state is the coupled field's, exactly;
* the catch-up after the first forward on the new grid (``make_clean_catchup``) for every kind of hand-over.
"""

import hashlib
import math

import numpy as np
import pytest
import torch

from ....pipelines.minimax_h3 import c2s_schedule as c2s
from ....pipelines.minimax_h3.c2s_channel_handover import (
    CHANNEL_DEFAULT_RAMP,
    CHANNEL_KINDS,
    ChannelHandover,
    ChannelHandoverSpec,
    ChannelTables,
    make_clean_catchup,
    make_coupled_expand_clean,
    resample_per_cell,
)
from ....pipelines.minimax_h3.c2s_spectral import (
    band_catchup,
    channel_match_gain,
    channel_match_gain_radial,
    channel_slope_gain,
    dct2,
    dct_radial_frequency,
    fit_channel_slopes,
    frequency_ramp,
    idct2,
    spectral_expand,
    spectral_expand_clean,
    token_band_catchup,
    token_expand_clean,
    token_features,
    token_match_gain,
    top_move_gain,
)

F64 = torch.float64
GRIDS = ((24, 42), (32, 56), (40, 70), (48, 84))
SLOPES = (0.4, 1.0, 2.0, 3.0)  # two flat channels, SPEED's premise, one steep channel
CLIPS = ("clip_a", "clip_b", "clip_c")


@pytest.fixture(autouse=True, scope="module")
def _few_torch_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 4))
    yield
    torch.set_num_threads(before)


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _randn(shape, seed):
    return torch.randn(tuple(shape), generator=_gen(seed), dtype=F64)


def _law_map(grid, slopes=SLOPES):
    """Native power map under the per-cell law with a power-law spectrum per channel (see the spectral tests)."""
    per_cell = (dct_radial_frequency(*grid) / grid[0]).clamp(min=0.25 / grid[0])
    return per_cell.unsqueeze(0) ** (-torch.as_tensor(slopes, dtype=F64).reshape(-1, 1, 1))


def _token_law_map(grid, slopes=SLOPES):
    half = (grid[0] // 2, grid[1] // 2)
    per_cell = (dct_radial_frequency(*half) / half[0]).clamp(min=0.25 / half[0])
    one = per_cell.unsqueeze(0) ** (-torch.as_tensor(slopes, dtype=F64).reshape(-1, 1, 1))  # (C, ht, wt)
    scale = torch.tensor([1.0, 0.1, 0.12, 0.05], dtype=F64).reshape(1, 4, 1, 1)
    return one.unsqueeze(1) * scale


def _write_tables(path, grids=GRIDS, level=(1.0, 1.3, 0.8), spike=4.0):
    """A tables file like c2s_channel_tables.py writes: per clip the law's map times a level, and a grid-locked
    line on the last row of column 0 of channel 1 (``spike`` times the law)."""
    arrays = {"grids": np.asarray(grids, dtype=np.int64), "clips": np.asarray(CLIPS)}
    full = max(grids, key=lambda g: g[0] * g[1])
    for h, w in grids:
        base = _law_map((h, w))
        base[1, h - 1, 0] *= spike
        arrays[f"dct_{h}x{w}"] = torch.stack([value * base for value in level]).numpy()
        arrays[f"tok_{h}x{w}"] = torch.stack([value * _token_law_map((h, w)) for value in level]).numpy()
    pooled_full = torch.from_numpy(arrays[f"dct_{full[0]}x{full[1]}"]).mean(dim=0)
    arrays["slopes"] = fit_channel_slopes(pooled_full, 8.0, full[0] / 2.0)[0].numpy()
    arrays["meta"] = np.asarray("{}")
    np.savez(path, **arrays)
    return str(path)


@pytest.fixture(scope="module")
def tables_file(tmp_path_factory):
    return _write_tables(tmp_path_factory.mktemp("channel_tables") / "channel_spectra_test.npz")


# ------------------------------------------------------------------------------------------------- 1. The request field


def test_spec_defaults_keys_and_refusals(tables_file, expect_error):
    assert ChannelHandoverSpec.from_any(None) is None
    spec = ChannelHandoverSpec.from_any({"tables": tables_file})
    assert (spec.kind, spec.top, spec.top_band, spec.ramp, spec.clip, spec.smooth) == (
        "match",
        "keep",
        (1, 1),
        (2.0, 4.0),
        (0.25, 2.0),
        2,
    )
    assert (spec.exclude, spec.power, spec.flat_cut, spec.token_gain, spec.token_mean, spec.token_detail) == (
        (),
        1.0,
        None,
        "match",
        1.0,
        None,
    )
    assert CHANNEL_DEFAULT_RAMP == (2.0, 4.0) and CHANNEL_KINDS == ("none", "match", "match_radial", "slope", "token")
    assert ChannelHandoverSpec.from_any(spec) is spec
    everything = {
        "kind": "slope", "tables": tables_file, "top": "move", "top_band": [2, 0], "ramp": None, "clip": [0.5, 1.0],
        "smooth": 0, "exclude": ["clip_b"], "power": 2.0, "flat_cut": [1.3, 4, 6],
    }  # fmt: skip
    spec = ChannelHandoverSpec.from_any(everything)
    assert (spec.kind, spec.top, spec.top_band, spec.ramp, spec.clip, spec.smooth) == (
        "slope",
        "move",
        (2, 0),
        None,
        (0.5, 1.0),
        0,
    )
    assert (spec.exclude, spec.power, spec.flat_cut) == (("clip_b",), 2.0, (1.3, 4.0, 6.0))
    assert ChannelHandoverSpec.from_any(spec.to_dict()) == spec  # plain JSON types, and they parse back
    token = ChannelHandoverSpec.from_any(
        {"kind": "token", "token_gain": "class", "token_mean": None, "token_detail": 0.6, "tables": tables_file}
    )
    assert (token.token_gain, token.token_mean, token.token_detail) == ("class", None, 0.6)
    assert ChannelHandoverSpec.from_any({"kind": "none"}).tables is None  # SPEED's expansion needs no tables
    assert ChannelHandoverSpec.from_any({"kind": "none", "top": "drop"}).top == "drop"
    assert ChannelHandoverSpec.from_any({"kind": "token", "token_gain": "none"}).tables is None
    assert ChannelHandoverSpec.from_any({"tables": tables_file, "exclude": "clip_a"}).exclude == ("clip_a",)
    bad = [
        {"kind": "match"},  # no tables
        {"kind": "slope"},
        {"kind": "token"},  # token_gain match needs tables
        {"kind": "none", "top": "move"},  # the moved lines need the target's power
        {"kind": "none", "flat_cut": [1.3, 4, 6]},  # the slopes come from the tables
        {"kind": "equal", "tables": tables_file},
        {"kind": "match", "tables": tables_file, "top": "shift"},
        {"kind": "token", "tables": tables_file, "top": "drop"},
        {"kind": "token", "tables": tables_file, "power": 2.0},
        {"kind": "token", "tables": tables_file, "flat_cut": [1.3, 4, 6]},
        {"kind": "match", "tables": tables_file, "top": "drop", "top_band": [0, 0]},
        {"kind": "match", "tables": tables_file, "top_band": [-1, 1]},
        {"kind": "match", "tables": tables_file, "top_band": [1]},
        {"kind": "match", "tables": tables_file, "ramp": [4, 2]},
        {"kind": "match", "tables": tables_file, "clip": [2, 0.25]},
        {"kind": "match", "tables": tables_file, "smooth": -1},
        {"kind": "match", "tables": tables_file, "power": -1},
        {"kind": "match", "tables": tables_file, "flat_cut": [1.3, 6, 4]},
        {"kind": "match", "tables": tables_file, "flat_cut": [1.3, 4]},
        {"kind": "token", "tables": tables_file, "token_gain": "full"},
        {"kind": "token", "tables": tables_file, "token_mean": -1},
        {"kind": "token", "tables": tables_file, "token_detail": -0.5},
        {"kind": "match", "tables": tables_file, "gain": "equal"},  # unknown key
        ["match"],
    ]
    for value in bad:
        with expect_error(ValueError, None):
            ChannelHandoverSpec.from_any(value)
    with expect_error(ValueError, None):
        ChannelHandover(None)


# -------------------------------------------------------------------------------------------------------- 2. The tables


def test_tables_are_the_clip_mean_and_clips_can_be_left_out(tables_file, expect_error):
    tables = ChannelTables(tables_file)
    assert tables.grids == GRIDS and tables.full == (48, 84) and tables.channels == 4 and tables.clips == CLIPS
    assert all(tables.measured(grid) for grid in GRIDS) and not tables.measured((34, 60))
    data = np.load(tables_file)
    for grid in GRIDS:
        assert tables.dct[grid].shape == (4, *grid) and tables.tok[grid].shape == (4, 4, grid[0] // 2, grid[1] // 2)
        assert torch.equal(tables.dct[grid], torch.from_numpy(data[f"dct_{grid[0]}x{grid[1]}"]).mean(dim=0))
        assert tables.dct_map(grid) is tables.dct[grid] and tables.token_map(grid) is tables.tok[grid]
    assert tables.sha256 == hashlib.sha256(open(tables_file, "rb").read()).hexdigest()
    assert float((tables.slopes - torch.tensor(SLOPES, dtype=F64)).abs().max()) < 0.1  # rings average the law
    without = ChannelTables(tables_file, exclude=["clip_b"])
    assert without.clips == ("clip_a", "clip_c")
    want = torch.from_numpy(data["dct_24x42"][[0, 2]]).mean(dim=0)
    assert torch.equal(without.dct[(24, 42)], want)
    assert (
        float((without.dct[(24, 42)] / tables.dct[(24, 42)] - 0.9 / (3.1 / 3)).abs().max()) < 1e-12
    )  # levels 1, 1.3, 0.8
    assert float((without.slopes - tables.slopes).abs().max()) < 1e-9  # the same shape, refitted
    with expect_error(ValueError, None):
        ChannelTables(tables_file, exclude=["clip_x"])
    with expect_error(ValueError, None):
        ChannelTables(tables_file, exclude=list(CLIPS))


def test_per_cell_law_for_a_grid_that_was_not_measured(tables_file, expect_error):
    full = _law_map((48, 84))
    assert torch.equal(resample_per_cell(full, (48, 84)), full)
    # a map that is log-linear in the index is resampled exactly (inside; the last line maps to the last line)
    rows = torch.arange(48, dtype=F64).reshape(48, 1)
    cols = torch.arange(84, dtype=F64).reshape(1, 84)
    log_linear = torch.exp(-0.05 * rows - 0.02 * cols).unsqueeze(0)
    small = resample_per_cell(log_linear, (24, 42), (0, 0))
    want = torch.exp(
        -0.05 * 2 * torch.arange(24, dtype=F64).reshape(24, 1) - 0.02 * 2 * torch.arange(42, dtype=F64).reshape(1, 42)
    )
    assert small.shape == (1, 24, 42) and float((small[0] / want - 1).abs().max()) < 1e-12
    # a grid-locked line: the last row of the map is the last row of every other grid, and it does not leak below
    spiked = torch.ones((1, 48, 84), dtype=F64)
    spiked[0, 47, :] = 9.0
    for grid in ((24, 42), (34, 60), (40, 70)):
        out = resample_per_cell(spiked, grid, (1, 1))
        assert (
            float((out[0, grid[0] - 1, : grid[1] - 1] - 9.0).abs().max()) < 1e-12
            and float((out[0, : grid[0] - 1] - 1.0).abs().max()) < 1e-12
        )
    leaking = resample_per_cell(spiked, (40, 70), (0, 0))  # without the rule the line is smeared
    assert float(leaking[0, 39, 0]) < 9.0 - 1e-6
    # the per-cell power law itself comes back (log-linear interpolation of a power law, away from the lowest indices)
    predicted = resample_per_cell(full, (32, 56), (1, 1))
    truth = _law_map((32, 56))
    mask = dct_radial_frequency(32, 56) >= 2.0
    mask[31, :] = False
    mask[:, 55] = False
    assert float(torch.log(predicted[:, mask] / truth[:, mask]).abs().max()) < 0.02
    # the tables: a grid between two measured ones, from both (linear in ln rows); outside the range, the nearest
    tables = ChannelTables(tables_file)
    between = tables.dct_map((36, 63))
    assert between.shape == (4, 36, 63)
    weight = (math.log(36) - math.log(32)) / (math.log(40) - math.log(32))
    want = torch.exp(
        (1 - weight) * torch.log(resample_per_cell(tables.dct[(32, 56)], (36, 63)))
        + weight * torch.log(resample_per_cell(tables.dct[(40, 70)], (36, 63)))
    )
    assert float((between / want - 1).abs().max()) < 1e-12
    truth = (3.1 / 3) * _law_map((36, 63))
    mask = dct_radial_frequency(36, 63) >= 3.0
    mask[35, :] = False
    mask[:, 62] = False
    assert float(torch.log(between[:, mask] / truth[:, mask]).abs().max()) < 0.04
    assert float(between[1, 35, 0] / truth[1, 35, 0]) == pytest.approx(4.0, rel=1e-3)  # the line stays on the last row
    below = tables.dct_map((20, 35))
    assert float((below / resample_per_cell(tables.dct[(24, 42)], (20, 35)) - 1).abs().max()) < 1e-12
    assert tables.token_map((36, 62)).shape == (4, 4, 18, 31)
    with expect_error(ValueError, None):
        tables.token_map((35, 62))


# -------------------------------------------------------------------------------------- 3. One operator per grid change


def test_operators_of_the_dct_kinds_are_the_library_gains_on_the_clip_mean_maps(tables_file, expect_error):
    tables = ChannelTables(tables_file)
    for src, dst in (
        ((24, 42), (48, 84)),
        ((24, 42), (32, 56)),
        ((32, 56), (40, 70)),
        ((40, 70), (48, 84)),
        ((24, 42), (36, 63)),
    ):
        ratio = c2s.growth_ratio(src[0] * src[1], dst[0] * dst[1])
        source, target = tables.dct_map(src), tables.dct_map(dst)
        match = ChannelHandover({"kind": "match", "tables": tables_file}).operator(src, dst)
        assert match.domain == "dct" and match.move is None and match.carried is None and match.kept_hw == src
        assert torch.equal(
            match.gain, channel_match_gain(source, target, smooth=2, top=(1, 1), ramp=(2.0, 4.0), clip=(0.25, 2.0))
        )
        radial = ChannelHandover({"kind": "match_radial", "tables": tables_file}).operator(src, dst)
        assert torch.equal(radial.gain, channel_match_gain_radial(source, target, ramp=(2.0, 4.0), clip=(0.25, 2.0)))
        slope = ChannelHandover({"kind": "slope", "tables": tables_file}).operator(src, dst)
        assert torch.equal(
            slope.gain, channel_slope_gain(*src, ratio, tables.slopes, ramp=(2.0, 4.0), clip=(0.25, 2.0))
        )
        plain = ChannelHandover({"kind": "none"}).operator(src, dst)
        assert plain.gain is None and plain.info == {
            "handover": "clean part",
            "kind": "none",
            "top": "keep",
            "ratio": round(ratio, 6),
            "top_band": [0, 0],
        }
        # these tables follow the per-cell law, so the measured match IS the slope law (above the fade, off the line)
        w = dct_radial_frequency(*src)
        mask = w >= 4.0
        mask[src[0] - 3 :, :] = False
        mask[:, src[1] - 3 :] = False
        want = ratio ** (0.5 * torch.tensor(SLOPES, dtype=F64) - 1.0)
        assert float((match.gain[:, mask] / want.reshape(4, 1) - 1).abs().max()) < 0.03
        assert float((slope.gain[:, mask] / want.reshape(4, 1) - 1).abs().max()) < 0.03
        assert float((match.gain[:, w <= 2.0] - 1).abs().max()) < 1e-12  # the layout band is not touched
        assert match.info["measured"] == [tables.measured(src), tables.measured(dst)]
        assert match.info["tables"] == "channel_spectra_test.npz" and match.info["tables_sha256"] == tables.sha256[:16]
        assert (
            len(match.info["gain_by_channel_w4"]) == 4
            and match.info["gain_min"] >= 0.25
            and match.info["gain_max"] <= 2.0
        )
    handover = ChannelHandover({"kind": "match", "tables": tables_file})
    assert handover.operator((24, 42), (48, 84)) is handover.operator((24, 42), (48, 84))  # made once
    assert handover.describe((24, 42), (48, 84)) == handover.operator((24, 42), (48, 84)).info
    # the grid-locked line of channel 1: 4 x the law on the last row of every grid. In place it lands on an ordinary
    # row of the target, so the match turns it down by sqrt(4) there
    gain = handover.operator((24, 42), (48, 84)).gain
    assert float(gain[1, 23, 0] / gain[1, 22, 0]) == pytest.approx(0.5, rel=0.05)
    # other settings reach the gain
    no_fade = (
        ChannelHandover({"kind": "match", "tables": tables_file, "ramp": None, "clip": [0.5, 1.0], "smooth": 0})
        .operator((24, 42), (48, 84))
        .gain
    )
    assert torch.equal(
        no_fade,
        channel_match_gain(
            tables.dct[(24, 42)], tables.dct[(48, 84)], smooth=0, top=(1, 1), ramp=None, clip=(0.5, 1.0)
        ),
    )
    assert float(no_fade.max()) == 1.0 and float(no_fade.min()) >= 0.5
    left_out = ChannelHandover({"kind": "match", "tables": tables_file, "exclude": ["clip_b"]})
    assert left_out.tables.clips == ("clip_a", "clip_c") and left_out.operator((24, 42), (48, 84)).info["clips"] == [
        "clip_a",
        "clip_c",
    ]
    with expect_error(ValueError, None):
        handover.operator((48, 84), (24, 42))
    with expect_error(ValueError, None):
        ChannelHandover({"kind": "none"}).tables


def test_top_lines_dropped_or_moved(tables_file):
    tables = ChannelTables(tables_file)
    src, dst = (24, 42), (48, 84)
    plain = ChannelHandover({"kind": "match", "tables": tables_file}).operator(src, dst)
    drop = ChannelHandover({"kind": "match", "tables": tables_file, "top": "drop"}).operator(src, dst)
    assert drop.kept_hw == (23, 41) and drop.move is None and drop.carried is None and drop.info["top_band"] == [1, 1]
    assert float(drop.gain[:, 23, :].abs().max()) == 0.0 and float(drop.gain[:, :, 41].abs().max()) == 0.0
    assert torch.equal(drop.gain[:, :23, :41], plain.gain[:, :23, :41])
    assert drop.info["gain_min"] > 0.0  # the report's numbers are for the kept rectangle
    only_drop = ChannelHandover({"kind": "none", "top": "drop", "top_band": [2, 0]}).operator(src, dst)
    assert only_drop.gain.shape == (1, 24, 42) and only_drop.kept_hw == (22, 42)
    assert float(only_drop.gain[0, :22].min()) == 1.0 and float(only_drop.gain[0, 22:].max()) == 0.0
    move = ChannelHandover({"kind": "match", "tables": tables_file, "top": "move"}).operator(src, dst)
    assert move.kept_hw == (23, 41) and torch.equal(
        move.gain, plain.gain
    )  # the block's gain; the lines leave through `move`
    wanted = top_move_gain(tables.dct[src], tables.dct[dst], 1, 1, smooth=2, clip=(0.25, 2.0))
    assert torch.equal(move.move.row_gain, wanted.row_gain) and torch.equal(move.move.col_gain, wanted.col_gain)
    mask = torch.zeros(dst, dtype=torch.bool)
    mask[:23, :41] = True
    mask[47, :41] = True
    mask[:23, 83] = True
    mask[47, 83] = True
    assert torch.equal(move.carried, mask)
    # the line of channel 1 sits on the last row of BOTH grids, 4 x the law each: moved, it keeps its per-cell size,
    # i.e. its DCT coefficient grows by r, and the move gain is the law's own (the ratio of the two lines)
    assert float(move.move.row_gain[1, 0, 0]) == pytest.approx(
        float(torch.sqrt(tables.dct[dst][1, 47, 0] / (4 * tables.dct[src][1, 23, 0]))), rel=1e-12
    )
    # applied: the clean part of the new state has nothing left on row 23 and the line on row 47
    field = _randn((1, 4, 2, *dst), 1)
    sigma = 0.85
    clean = (1 - sigma) * _randn((1, 4, 2, *src), 2)
    state = sigma * idct2(field[..., :24, :42]) + clean
    for operator, row23, row47 in ((plain, True, False), (drop, False, False), (move, False, True)):
        out, aligned = operator.apply(state, sigma, field)
        picture = dct2(out) - aligned * field
        assert (float(picture[..., 23, :41].abs().max()) > 1e-3) is row23
        assert (float(picture[..., 47, :41].abs().max()) > 1e-3) is row47
        assert float(picture[..., 24:47, :].abs().max()) < 1e-12
    out, aligned = move.apply(state, sigma, field)
    want, _ = spectral_expand_clean(state, dst, sigma, None, field, plain.gain, move=wanted)
    assert torch.equal(out, want)


def test_power_and_flat_cut(tables_file):
    tables = ChannelTables(tables_file)
    src, dst = (24, 42), (48, 84)
    plain = ChannelHandover({"kind": "match", "tables": tables_file}).operator(src, dst).gain
    squared = ChannelHandover({"kind": "match", "tables": tables_file, "power": 2.0}).operator(src, dst)
    want = torch.where(plain < 1.0, plain * plain, plain).clamp(min=0.25)
    assert float((squared.gain - want).abs().max()) < 1e-15 and squared.info["power"] == 2.0
    assert torch.equal(squared.gain[plain >= 1.0], plain[plain >= 1.0])  # only the gains below 1 change
    assert float(squared.gain[0].min()) < float(plain[0].min())  # the flattest channel is shrunk more
    cut = ChannelHandover({"kind": "match", "tables": tables_file, "flat_cut": [1.3, 4.0, 6.0]}).operator(src, dst)
    assert cut.info["flat_cut_channels"] == [0, 1]  # slopes 0.4 and 1.0
    w = dct_radial_frequency(*src)
    assert float(cut.gain[:2][:, w >= 6.0].abs().max()) == 0.0  # flat channels: nothing above w = 6
    assert torch.equal(cut.gain[:2][:, w <= 4.0], plain[:2][:, w <= 4.0]) and torch.equal(cut.gain[2:], plain[2:])
    middle = (w > 4.0) & (w < 6.0)
    assert (
        float((cut.gain[0][middle] - plain[0][middle] * (1 - frequency_ramp(w[middle], 4.0, 6.0))).abs().max()) < 1e-15
    )
    alone = ChannelHandover({"kind": "none", "tables": tables_file, "flat_cut": [1.3, 4.0, 6.0]}).operator(src, dst)
    assert (
        alone.gain.shape == (4, 24, 42)
        and float(alone.gain[2:].min()) == 1.0
        and float(alone.gain[0][w >= 6.0].max()) == 0.0
    )
    # the catch-up mask of a cut: per channel, True where the gain left clean part, nothing outside the old block
    for operator in (cut, alone):
        assert (
            operator.carried.shape == (4, 1, 48, 84)
            and operator.carried.dtype == torch.bool
            and operator.info["carried_per_channel"]
        )
        assert torch.equal(operator.carried[:, 0, :24, :42], operator.gain > 0) and not bool(
            operator.carried[:, 0, 24:, :].any()
        )
        assert not bool(operator.carried[:, 0, :, 42:].any()) and bool(operator.carried[2:, 0, :24, :42].all())
        assert not bool(operator.carried[:2, 0, :24, :42][:, w >= 6.0].any()) and bool(
            operator.carried[:2, 0, :24, :42][:, w <= 4.0].all()
        )
    dropped = ChannelHandover(
        {"kind": "match", "tables": tables_file, "flat_cut": [1.3, 4.0, 6.0], "top": "drop"}
    ).operator(src, dst)
    assert (
        dropped.kept_hw == (23, 41)
        and not bool(dropped.carried[:, 0, 23, :].any())
        and not bool(dropped.carried[:, 0, :, 41].any())
    )
    everything = ChannelHandover({"kind": "none", "tables": tables_file, "flat_cut": [99.0, 6.0, 8.0]}).operator(
        src, dst
    )
    assert (
        everything.info["flat_cut_channels"] == [0, 1, 2, 3] and float(everything.gain[:, w >= 8.0].max()) == 0.0
    )  # a keep limit
    moved = ChannelHandover(
        {"kind": "match", "tables": tables_file, "flat_cut": [1.3, 4.0, 6.0], "top": "move"}
    ).operator(src, dst)
    assert moved.carried.shape == (48, 84) and "carried_per_channel" not in moved.info  # the move's plane mask stays
    assert float((tables.slopes[:2] - torch.tensor(SLOPES[:2], dtype=F64)).abs().max()) < 0.1


def test_token_operators(tables_file):
    tables = ChannelTables(tables_file)
    src, dst = (24, 42), (48, 84)
    plain = ChannelHandover({"kind": "token", "token_gain": "none"}).operator(src, dst)
    assert plain.domain == "token" and plain.gain is None and plain.kept_hw == src and plain.carried is None
    match = ChannelHandover({"kind": "token", "tables": tables_file}).operator(src, dst)
    want = token_match_gain(
        tables.tok[src], tables.tok[dst], mean_gain=1.0, smooth=2, ramp=(2.0, 4.0), clip=(0.25, 2.0)
    )
    assert (
        torch.equal(match.gain, want)
        and match.gain.shape == (4, 4, 12, 21)
        and float((match.gain[:, 0] - 1).abs().max()) == 0.0
    )
    by_class = ChannelHandover(
        {"kind": "token", "tables": tables_file, "token_gain": "class", "token_mean": None}
    ).operator(src, dst)
    assert by_class.gain.shape == (4, 4, 1, 1)
    assert torch.equal(
        by_class.gain,
        token_match_gain(tables.tok[src], tables.tok[dst], per_class=True, mean_gain=None, clip=(0.25, 2.0)),
    )
    assert set(by_class.info["gain_by_feature"]) == {"mean", "col", "row", "diag"}
    means_only = ChannelHandover({"kind": "token", "token_gain": "none", "token_detail": 0.0}).operator(src, dst)
    assert means_only.gain.flatten().tolist() == [1.0, 0.0, 0.0, 0.0]
    fixed = ChannelHandover(
        {"kind": "token", "tables": tables_file, "token_gain": "class", "token_detail": 0.6}
    ).operator(src, dst)
    assert float((fixed.gain[:, 1:] - 0.6).abs().max()) == 0.0 and float((fixed.gain[:, 0] - 1).abs().max()) == 0.0
    field = _randn((1, 4, 2, *dst), 3)
    sigma = 0.85
    state = sigma * idct2(field[..., :24, :42]) + (1 - sigma) * _randn((1, 4, 2, *src), 4)
    for operator in (plain, match, by_class, means_only):
        out, aligned = operator.apply(state, sigma, field)
        want, want_sigma = token_expand_clean(state, dst, sigma, None, field, operator.gain)
        assert torch.equal(out, want) and aligned == want_sigma
    out, aligned = means_only.apply(state, sigma, field)
    features = token_features(out - aligned * idct2(field))
    assert float(features[..., 1:, :, :].abs().max()) < 1e-12  # only the token means crossed
    unmeasured = ChannelHandover({"kind": "token", "tables": tables_file}).operator((24, 42), (36, 62))
    assert unmeasured.gain.shape == (4, 4, 12, 21) and unmeasured.info["measured"] == [True, False]


# ------------------------------------------------------------------ 4. The pipeline's re-grid function and the catch-up


def _regrid(expand, latents, dst, sigma):
    return expand(
        latents,
        src_grid=tuple(latents.shape[-2:]),
        dst_grid=dst,
        sigma_from=sigma,
        sigma_to=None,
        generator=None,
        stage_index=1,
    )


def test_coupled_expand_clean_with_kind_none_is_the_coupled_expansion_bit_for_bit(expect_error):
    lead = (1, 4, 3)
    field = dct2(_randn((*lead, 48, 84), 10).to(torch.float32))  # as coupled_noise_field makes it
    expand = make_coupled_expand_clean(field, {"kind": "none"})
    assert expand.last_expand is None and expand.last_gain == {} and isinstance(expand.handover, ChannelHandover)
    latents = idct2(field[..., :24, :42]).to(torch.float32)  # the coupled initial noise
    latents = (0.9 * latents + 0.1 * _randn((*lead, 24, 42), 11).to(torch.float32)).to(torch.float32)
    for dst, sigma in (((32, 56), 0.9), ((40, 70), 0.86), ((48, 84), 0.83)):
        want, want_sigma = spectral_expand(latents, dst, sigma, noise=field[..., : dst[0], : dst[1]])
        got, got_sigma = _regrid(expand, latents, dst, sigma)
        assert torch.equal(got, want) and got_sigma == want_sigma and got.dtype == torch.float32
        info = expand.last_expand
        assert info["x"] is got and info["sigma"] == got_sigma and info["grid"] == dst and info["domain"] == "dct"
        assert (
            info["low_hw"] == tuple(latents.shape[-2:])
            and info["src_hw"] == tuple(latents.shape[-2:])
            and info["carried"] is None
        )
        assert torch.equal(info["noise"], field[..., : dst[0], : dst[1]])
        assert expand.last_gain["kind"] == "none" and expand.last_gain["handover"] == "clean part"
        latents = got
    with expect_error(ValueError, None):
        _regrid(expand, latents[..., :24, :42], (50, 84), 0.9)  # larger than the field
    with expect_error(ValueError, None):
        _regrid(expand, latents[:, :2, :, :24, :42], (32, 56), 0.9)  # other channels than the field


def test_any_gain_leaves_the_coupled_noise_exactly(tables_file):
    """Two requests that differ only in the noise field but hold the same clean part: after a chain of gained
    grid changes their states differ by the noise alone, sigma~ * (the new grid's noise), and their clean parts
    are equal. So the state stays `sigma * Z + C` through every kind of hand-over."""
    lead = (1, 4, 2)
    fields = [dct2(_randn((*lead, 48, 84), seed)) for seed in (20, 21)]
    clean = 0.1 * _randn((*lead, 24, 42), 22)
    specs = [
        {"kind": "match", "tables": tables_file},
        {"kind": "match_radial", "tables": tables_file, "clip": [0.25, 4.0]},
        {"kind": "slope", "tables": tables_file, "top": "drop"},
        {"kind": "match", "tables": tables_file, "top": "move", "power": 2.0},
        {"kind": "match", "tables": tables_file, "flat_cut": [1.3, 4.0, 6.0]},
        {"kind": "token", "tables": tables_file},
        {"kind": "token", "tables": tables_file, "token_gain": "class", "token_mean": None},
    ]
    for spec in specs:
        pictures = []
        for field in fields:
            expand = make_coupled_expand_clean(field, spec)
            state, sigma = 0.9 * idct2(field[..., :24, :42]) + clean, 0.9
            for dst, next_sigma in (((32, 56), 0.86), ((40, 70), 0.83), ((48, 84), 0.8)):
                state, aligned = _regrid(expand, state, dst, sigma)
                assert aligned == pytest.approx(
                    c2s.aligned_sigma(
                        sigma,
                        math.sqrt(dst[0] * dst[1] / expand.last_expand["src_hw"][0] / expand.last_expand["src_hw"][1]),
                    ),
                    rel=1e-12,
                )
                # one "Euler step" that only lowers the noise: the state stays sigma * Z + C
                state = state - (aligned - next_sigma) * idct2(field[..., : dst[0], : dst[1]])
                sigma = next_sigma
                assert expand.last_gain["kind"] == spec["kind"]
            pictures.append(state - sigma * idct2(field))
        assert float((pictures[0] - pictures[1]).abs().max()) < 1e-11, spec
        assert float(pictures[0].abs().max()) > 1e-3


def test_restart_sigma_is_the_same_clean_part_at_a_higher_sigma(tables_file, expect_error):
    lead = (1, 4, 2)
    field = dct2(_randn((*lead, 48, 84), 40))
    clean = 0.1 * _randn((*lead, 24, 42), 41)
    sigma, dst = 0.8125, (48, 84)
    state = (sigma * idct2(field[..., :24, :42]) + clean).to(torch.float32)
    noise = idct2(field)
    for spec in ({"kind": "none"}, {"kind": "match", "tables": tables_file}, {"kind": "token", "tables": tables_file}):
        base, aligned = _regrid(make_coupled_expand_clean(field, spec), state, dst, sigma)
        # a restart at or below the aligned sigma changes nothing
        same = make_coupled_expand_clean(field, spec, restart_sigma=aligned - 0.01)
        got, got_sigma = _regrid(same, state, dst, sigma)
        assert torch.equal(got, base) and got_sigma == aligned and "restart_sigma" not in same.last_gain
        restart = 0.95
        expand = make_coupled_expand_clean(field, spec, restart_sigma=restart)
        got, got_sigma = _regrid(expand, state, dst, sigma)
        assert got_sigma == restart and got.dtype == torch.float32 and aligned < restart
        want = restart * noise + (1 - restart) / (1 - aligned) * (base.double() - aligned * noise)
        assert float((got.double() - want).abs().max()) < 5e-6, spec  # `base` is rounded to float32
        assert expand.last_gain["restart_sigma"] == restart and expand.last_gain["aligned_sigma"] == aligned
        assert expand.last_gain["clean_scale"] == pytest.approx((1 - restart) / (1 - aligned), abs=1e-6)
        assert expand.last_expand["sigma"] == restart and expand.last_expand["x"] is got
    # the noise of the restarted state is the coupled field at the restart sigma, exactly: two fields, one clean part
    pictures = []
    for seed in (42, 43):
        other = dct2(_randn((*lead, 48, 84), seed))
        expand = make_coupled_expand_clean(other, {"kind": "match", "tables": tables_file}, restart_sigma=0.95)
        got, got_sigma = _regrid(expand, sigma * idct2(other[..., :24, :42]) + clean, dst, sigma)
        assert got_sigma == 0.95 and got.dtype == torch.float64
        pictures.append(got - 0.95 * idct2(other))
    assert float((pictures[0] - pictures[1]).abs().max()) < 1e-11 and float(pictures[0].abs().max()) > 1e-4
    # and it is the plain hand-over's clean part times (1 - s3) / (1 - sigma~)
    plain, aligned = _regrid(
        make_coupled_expand_clean(other, {"kind": "match", "tables": tables_file}),
        sigma * idct2(other[..., :24, :42]) + clean,
        dst,
        sigma,
    )
    assert float((pictures[1] - (1 - 0.95) / (1 - aligned) * (plain - aligned * idct2(other))).abs().max()) < 1e-11
    for bad in (0.0, 1.0, 1.5):
        with expect_error(ValueError, None):
            make_coupled_expand_clean(field, {"kind": "none"}, restart_sigma=bad)


def test_clean_catchup_for_every_kind_of_hand_over(tables_file, expect_error):
    lead = (1, 4, 2)
    field = dct2(_randn((*lead, 48, 84), 30))
    src, dst, sigma, sigma_next = (24, 42), (48, 84), 0.8125, 0.7955
    state = (sigma * idct2(field[..., :24, :42]) + (1 - sigma) * _randn((*lead, *src), 31)).to(torch.float32)
    aim = _randn((*lead, *dst), 32)
    noise_big = idct2(field)
    cases = [
        ({"kind": "none"}, "dct"),
        ({"kind": "match", "tables": tables_file}, "dct"),
        ({"kind": "match", "tables": tables_file, "top": "drop"}, "dct"),
        ({"kind": "match", "tables": tables_file, "top": "move"}, "dct"),
        ({"kind": "match", "tables": tables_file, "flat_cut": [1.3, 4.0, 6.0]}, "dct"),
        ({"kind": "token", "tables": tables_file}, "token"),
    ]
    for spec, domain in cases:
        expand = make_coupled_expand_clean(field, spec)
        with expect_error(RuntimeError, None):
            make_clean_catchup(expand)(state, src_grid=dst, dst_grid=dst, sigma_from=sigma_next)  # nothing expanded yet
        before, aligned = _regrid(expand, state, dst, sigma)
        info = expand.last_expand
        assert info["domain"] == domain
        # what the device holds and returns: bfloat16 values as float32
        before_device = before.to(torch.bfloat16).to(torch.float32)
        sigma_device = float(torch.tensor(aligned, dtype=torch.float32))
        after = (before_device.double() + (sigma_next - sigma_device) * (noise_big - aim)).to(torch.float32)
        for band in ("new", "all", "all_x0"):
            for strength in (1.0, 0.5):
                catchup = make_clean_catchup(expand, strength, band=band)
                got = catchup(
                    after,
                    src_grid=dst,
                    dst_grid=dst,
                    sigma_from=sigma_next,
                    sigma_to=None,
                    generator=None,
                    stage_index=1,
                )
                if domain == "token":
                    want = token_band_catchup(
                        before_device, after, src, sigma_device, sigma_next, field, strength, band
                    )
                else:
                    want = band_catchup(
                        before_device,
                        after,
                        info["low_hw"],
                        sigma_device,
                        sigma_next,
                        field,
                        strength,
                        band,
                        carried=info["carried"],
                    )
                assert torch.equal(got, want) and got.dtype == torch.float32
                record = catchup.last_catchup
                assert (record["strength"], record["band"], record["domain"]) == (strength, band, domain)
                assert (
                    record["sigma_before"] == sigma_device
                    and record["sigma_after"] == sigma_next
                    and record["change_rms"] > 0
                )
        # band "new", full strength: every coefficient the hand-over left without clean part is on the straight path
        got = make_clean_catchup(expand, 1.0, round_bf16=True)(
            after, src_grid=dst, dst_grid=dst, sigma_from=sigma_next
        ).double()
        on_path = sigma_next * noise_big + (1 - sigma_next) * aim
        if domain == "token":
            new = torch.ones((4, 24, 42), dtype=torch.bool)
            new[:, :12, :21] = False
            difference = (dct2(token_features(got)) - dct2(token_features(on_path)))[..., new]
        else:
            carried = info["carried"]
            if carried is None:
                carried = torch.zeros(dst, dtype=torch.bool)
                carried[: info["low_hw"][0], : info["low_hw"][1]] = True
            assert (carried.ndim == 4) == ("flat_cut" in spec)  # a cut gives one mask per channel
            difference = (dct2(got) - dct2(on_path))[~carried.broadcast_to(got.shape)]
            assert difference.numel() > 0
        assert float(difference.abs().max()) < 0.05, spec  # bfloat16 rounding of the state, divided by the step
        with expect_error(ValueError, None):
            make_clean_catchup(expand)(
                after, src_grid=src, dst_grid=dst, sigma_from=sigma_next
            )  # a catch-up changes no grid
    # kind none: the same numbers as the library call the old hand-over's catch-up makes (rectangle = the old grid)
    expand = make_coupled_expand_clean(field, {"kind": "none"})
    before, aligned = _regrid(expand, state, dst, sigma)
    assert expand.last_expand["low_hw"] == src and expand.last_expand["carried"] is None
    # a dropped top line is a smaller rectangle: its coefficients are caught up like new ones
    expand = make_coupled_expand_clean(field, {"kind": "none", "top": "drop"})
    _regrid(expand, state, dst, sigma)
    assert expand.last_expand["low_hw"] == (23, 41)
