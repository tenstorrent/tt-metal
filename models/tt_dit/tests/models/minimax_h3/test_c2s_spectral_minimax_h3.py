# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only gate for the Coarse-to-Sparse spectral tools (``pipelines/minimax_h3/c2s_spectral.py``).

No device. What is pinned:

* the orthonormal DCT against scipy and against the plain cosine sum;
* SPEED's expansion: the algorithm written out with scipy, the exact identity of its appendix A.2 with
  ``r = sqrt(N_new / N_old)`` for integer, non-integer and one-axis growth, and that another ``r`` breaks it;
* the statistics of the new coefficients and determinism with a seeded generator;
* the catch-up of the new coefficients after the first forward on a larger grid (``band_catchup``);
* the equalised expansion (``gain=``): ``None`` and a gain of ones are today's output bit for bit, the carried
  coefficient is ``g c + sigma sqrt(1 - g^2) n``, the noise stays white, and the gain tables (radial frequency
  of a DCT coefficient, ``equal``, ``taper``);
* the noise-free resize and the frequency units (token grid of short side ``h`` = Nyquist index ``h``);
* the spectrum tools: white noise = 1, known power laws, and the authors' own spectra and constants;
* the clean-part hand-over (``spectral_expand_clean``): without a gain it is the coupled expansion bit for bit,
  with a gain of ones to float precision; any gain (above 1 too) leaves the noise white at the aligned sigma;
  the top lines dropped or moved; the catch-up with a mask of carried coefficients;
* the token lattice (``token_features``, ``token_lift``, ``token_expand_clean``, ``token_expand``,
  ``token_band_catchup``): orthonormal, a constant stays a constant, a row-to-row alternation of the small grid
  lands on the row-to-row alternation of the large grid;
* the per-channel tables: power maps, radial DCT spectra, slopes, and the gains made from them (channel power
  match on the plane and radial, channel slope law, top lines, token features).
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ....pipelines.minimax_h3 import c2s_schedule as c2s
from ....pipelines.minimax_h3.c2s_spectral import (
    HANDOVER_GAINS,
    TOKEN_FEATURES,
    TopMove,
    band_catchup,
    channel_match_gain,
    channel_match_gain_radial,
    channel_slope_gain,
    dct2,
    dct_matrix,
    dct_power_map,
    dct_radial_frequency,
    dct_radial_spectrum,
    drop_top,
    equal_gain,
    fit_channel_slopes,
    fit_power_law,
    frequency_ramp,
    handover_gain,
    idct2,
    radial_bin_index,
    smooth_dct_plane,
    spatial_power_spectrum,
    spectral_expand,
    spectral_expand_clean,
    spectral_resize,
    taper_gain,
    temporal_power_spectrum,
    token_band_catchup,
    token_expand,
    token_expand_clean,
    token_features,
    token_features_inverse,
    token_lift,
    token_match_gain,
    token_power_map,
    top_move_gain,
)

PAGE = json.loads((Path(__file__).parent / "c2s_page_schedules.json").read_text(encoding="utf-8"))
F64 = torch.float64


@pytest.fixture(autouse=True, scope="module")
def _few_torch_threads():
    """These tests are tiny: keep them off the other cores (a device run may be timing on the same host)."""
    before = torch.get_num_threads()
    torch.set_num_threads(min(before, 4))
    yield
    torch.set_num_threads(before)


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def _randn(shape, seed):
    return torch.randn(tuple(shape), generator=_gen(seed), dtype=F64)


# ----------------------------------------------------------------------------------------------------------- 1. The DCT


def test_dct_matrix_is_orthonormal():
    for n in (1, 2, 3, 7, 24, 42, 48, 84):
        d = dct_matrix(n)
        assert d.dtype == F64 and d.shape == (n, n)
        assert torch.allclose(d @ d.T, torch.eye(n, dtype=F64), atol=1e-13, rtol=0)
        assert torch.allclose(d.T @ d, torch.eye(n, dtype=F64), atol=1e-13, rtol=0)
        assert torch.allclose(d[0], torch.full((n,), 1 / math.sqrt(n), dtype=F64), atol=1e-15, rtol=0)
        d.zero_()  # a copy: the library's own matrix is untouched
        assert float(dct_matrix(n).abs().sum()) > 0


def test_dct2_matches_the_cosine_sum_definition():
    x = _randn((5, 7), 0)
    height, width = x.shape
    want = torch.zeros(height, width, dtype=F64)
    for k in range(height):
        for m in range(width):
            total = 0.0
            for i in range(height):
                for j in range(width):
                    total += (
                        float(x[i, j])
                        * math.cos(math.pi * (2 * i + 1) * k / (2 * height))
                        * math.cos(math.pi * (2 * j + 1) * m / (2 * width))
                    )
            scale = math.sqrt((1 if k == 0 else 2) / height) * math.sqrt((1 if m == 0 else 2) / width)
            want[k, m] = scale * total
    assert float((dct2(x) - want).abs().max()) < 1e-13
    assert float((idct2(want) - x).abs().max()) < 1e-13


def test_dct2_matches_scipy():
    scipy_fft = pytest.importorskip("scipy.fft")
    for shape in ((24, 42), (40, 70), (48, 84), (7, 13), (3, 2, 5, 12, 21)):
        x = _randn(shape, 1)
        want = scipy_fft.dctn(x.numpy(), type=2, norm="ortho", axes=(-2, -1))
        got = dct2(x)
        assert got.dtype == F64 and got.shape == x.shape
        assert np.abs(got.numpy() - want).max() < 1e-12
        back = scipy_fft.idctn(want, type=2, norm="ortho", axes=(-2, -1))
        assert np.abs(idct2(torch.from_numpy(want)).numpy() - back).max() < 1e-12
        assert float((idct2(got) - x).abs().max()) < 1e-12
        # orthonormal: the sum of squares is kept (Parseval)
        assert float(got.pow(2).sum()) == pytest.approx(float(x.pow(2).sum()), rel=1e-12)


# ------------------------------------------------------------------------------------------ 2. Spectral noise expansion


def test_spectral_expand_is_speeds_algorithm():
    """SPEED's steps written out with scipy: per slice DCT, low block copied, new slots sigma * noise, inverse
    DCT, then Eq. (5) on the whole tensor and Eq. (6) for the time."""
    scipy_fft = pytest.importorskip("scipy.fft")
    x = _randn((1, 3, 4, 24, 42), 2).to(torch.float32)  # float32, like the pipeline's host latents
    target, sigma = (40, 70), 0.9612
    noise = _randn((1, 3, 4, 40, 70), 3)
    x_np, noise_np = x.double().numpy(), noise.numpy()
    want = np.empty((1, 3, 4, 40, 70))
    for index in np.ndindex(1, 3, 4):  # one (channel, frame) slice at a time
        big = sigma * noise_np[index]
        big[:24, :42] = scipy_fft.dctn(x_np[index], type=2, norm="ortho")
        want[index] = scipy_fft.idctn(big, type=2, norm="ortho")
    r = math.sqrt(40 * 70 / (24 * 42))
    factor = r / (1 + (r - 1) * sigma)
    want *= factor

    got, aligned = spectral_expand(x, target, sigma, noise=noise)
    assert got.dtype == torch.float32 and got.shape == (1, 3, 4, 40, 70)
    assert np.abs(got.double().numpy() - want).max() < 1e-5  # float32 output
    got64, aligned64 = spectral_expand(x.double(), target, sigma, noise=noise)
    assert got64.dtype == F64
    assert np.abs(got64.numpy() - want).max() < 1e-12
    assert aligned == aligned64 == pytest.approx(sigma * factor, rel=1e-15)
    assert aligned > sigma


IDENTITY_CASES = {
    "x2": ((24, 42), (48, 84)),  # 12x21 -> 24x42 tokens
    "five-thirds": ((24, 42), (40, 70)),  # 12x21 -> 20x35 tokens, a non-integer ratio
    "width-only": ((24, 42), (24, 84)),
    "height-only": ((24, 42), (48, 42)),
    "uneven-axes": ((14, 25), (48, 84)),  # the two sides grow by different factors
    "plus-one": ((40, 70), (41, 71)),
}


def _identity_error(small_hw, big_hw, sigma, ratio=None, seed=0):
    """Largest deviation of the expanded latent from ``(1 - sigma~) x0 + sigma~ n`` on the big grid.

    ``x0`` is a band-limited clean latent on the big grid and ``n`` unit white noise there. The small-grid
    latent is their low version at ``sigma``: the same picture on the small grid, plus the part of the noise
    the small grid can hold. The expansion gets the rest of ``n`` for its new coefficients.
    """
    h, w = small_hw
    lead = (2, 3, 2)
    x0_big = spectral_resize(_randn((*lead, h, w), seed), big_hw)
    n_big = _randn((*lead, *big_hw), seed + 1)
    spectrum = dct2(n_big)
    x0_small = spectral_resize(x0_big, small_hw)
    n_small = idct2(spectrum[..., :h, :w])
    x_small = (1 - sigma) * x0_small + sigma * n_small
    x_big, aligned = spectral_expand(x_small, big_hw, sigma, noise=spectrum)
    if ratio is not None:  # redo the last scaling and the time with another r
        true_ratio = math.sqrt(big_hw[0] * big_hw[1] / (h * w))
        x_big = x_big / c2s.kappa(sigma, true_ratio) * c2s.kappa(sigma, ratio)
        aligned = c2s.aligned_sigma(sigma, ratio)
    expected = (1 - aligned) * x0_big + aligned * n_big
    return float((x_big - expected).abs().max()), aligned


@pytest.mark.parametrize("case", list(IDENTITY_CASES))
def test_expansion_identity(case):
    small, big = IDENTITY_CASES[case]
    r = math.sqrt(big[0] * big[1] / (small[0] * small[1]))
    for sigma in (0.97645, 0.9, 0.5):
        error, aligned = _identity_error(small, big, sigma)
        assert error < 1e-10
        assert aligned == pytest.approx(r * sigma / (1 + (r - 1) * sigma), rel=1e-15)
        assert c2s.noise_to_signal(aligned) == pytest.approx(r * c2s.noise_to_signal(sigma), rel=1e-12)


@pytest.mark.parametrize(
    ("case", "ratio"),
    [
        ("width-only", 2.0),  # the side ratio of the axis that grew
        ("height-only", 2.0),
        ("uneven-axes", 48 / 14),  # the ratio of the heights
        ("uneven-axes", 84 / 25),  # the ratio of the widths
        ("x2", 2.02),  # one percent off
    ],
)
def test_expansion_identity_breaks_with_another_ratio(case, ratio):
    """Falsification: only ``r = sqrt(N_new / N_old)`` keeps the clean picture at the right level."""
    small, big = IDENTITY_CASES[case]
    good, _ = _identity_error(small, big, 0.5)
    bad, _ = _identity_error(small, big, 0.5, ratio=ratio)
    assert good < 1e-10
    assert bad > 1e-3


def test_low_version_of_white_noise_is_white_noise():
    """The helper's premise: cropping an orthonormal spectrum (unscaled) keeps unit white noise unit."""
    n_big = _randn((1, 8, 8, 48, 84), 4)
    n_small = idct2(dct2(n_big)[..., :24, :42])
    assert float(n_small.std()) == pytest.approx(1.0, rel=0.02)
    _, power = spatial_power_spectrum(n_small)
    assert float((power - 1).abs().max()) < 0.25


def test_new_coefficients_are_sigma_times_unit_noise():
    sigma = 0.9412
    x = _randn((1, 24, 6, 24, 42), 5)
    out, _ = spectral_expand(x, (40, 70), sigma, _gen(6))
    r = math.sqrt(40 * 70 / (24 * 42))
    coefficients = dct2(out) / c2s.kappa(sigma, r)
    # low block: the input's spectrum, copied unscaled
    assert float((coefficients[..., :24, :42] - dct2(x)).abs().max()) < 1e-11
    # every other coefficient: sigma * N(0, 1)
    new_slots = torch.ones(40, 70, dtype=torch.bool)
    new_slots[:24, :42] = False
    new = coefficients[..., new_slots]
    assert new.numel() == 24 * 6 * (40 * 70 - 24 * 42) == 258048
    assert abs(float(new.mean())) < 0.01 * sigma  # the standard error of the mean is 0.002 sigma
    assert float(new.std()) == pytest.approx(sigma, rel=0.01)  # the standard error is 0.0014 sigma
    assert float(new.pow(4).mean()) == pytest.approx(3 * sigma**4, rel=0.03)  # normal, not just the right width
    # each (channel, frame) slice has its own noise
    per_slice = new.reshape(24 * 6, -1)
    spread = per_slice.std(dim=1)
    assert float(spread.min()) > 0.9 * sigma and float(spread.max()) < 1.1 * sigma
    correlation = torch.corrcoef(per_slice[:12]) - torch.eye(12, dtype=F64)
    assert float(correlation.abs().max()) < 0.1


def test_expand_is_deterministic_with_a_seeded_generator():
    x = _randn((1, 4, 3, 12, 21), 7).float()
    a, sigma_a = spectral_expand(x, (16, 28), 0.97, _gen(11))
    b, sigma_b = spectral_expand(x, (16, 28), 0.97, _gen(11))
    c, _ = spectral_expand(x, (16, 28), 0.97, _gen(12))
    assert torch.equal(a, b) and sigma_a == sigma_b
    assert not torch.equal(a, c)
    # the draw: ONE torch.randn call of the output shape in float64
    noise = torch.randn((1, 4, 3, 16, 28), generator=_gen(11), dtype=F64)
    before = noise.clone()
    d, _ = spectral_expand(x, (16, 28), 0.97, noise=noise)
    assert torch.equal(a, d)
    assert torch.equal(noise, before)  # the caller's noise is not written to
    # the generator moves on: the next expansion with the same generator gets new noise
    generator = _gen(11)
    first, _ = spectral_expand(x, (16, 28), 0.97, generator)
    second, _ = spectral_expand(x, (16, 28), 0.97, generator)
    assert torch.equal(first, a) and not torch.equal(second, a)
    # the input is not written to either
    assert torch.equal(x, _randn((1, 4, 3, 12, 21), 7).float())


def test_expand_shapes_dtypes_and_argument_checks(expect_error):
    x = _randn((1, 2, 3, 12, 21), 8).float()
    out, _ = spectral_expand(x, (24, 42), 0.9, _gen(0))
    assert out.dtype == torch.float32 and out.shape == (1, 2, 3, 24, 42)
    out, _ = spectral_expand(x.double(), (24, 42), 0.9, _gen(0))
    assert out.dtype == F64
    out, _ = spectral_expand(x[0, 0, 0], (12, 22), 0.9, _gen(0))  # one slice, one more column
    assert out.shape == (12, 22)
    for bad_hw in ((12, 21), (11, 42), (24, 20)):
        with expect_error(ValueError, None):
            spectral_expand(x, bad_hw, 0.9, _gen(0))
    with expect_error(ValueError, None):
        spectral_expand(x, (24, 42), 0.9)  # neither a generator nor the noise
    with expect_error(ValueError, None):
        spectral_expand(x, (24, 42), 1.5, _gen(0))
    with expect_error(ValueError, None):
        spectral_expand(x, (24, 42), 0.9, noise=torch.zeros(1, 2, 3, 24, 41, dtype=F64))


def test_pure_noise_expands_to_pure_noise():
    x = _randn((1, 8, 8, 24, 42), 9)
    out, aligned = spectral_expand(x, (48, 84), 1.0, _gen(10))
    assert aligned == 1.0
    assert float(out.mean()) == pytest.approx(0.0, abs=0.01)
    assert float(out.std()) == pytest.approx(1.0, rel=0.01)
    _, power = spatial_power_spectrum(out)
    assert float((power - 1).abs().max()) < 0.2


def test_expand_gives_the_plan_its_model_sigma():
    """The schedule and the expansion agree on r and on the aligned sigma (latent grid = 2 x token grid)."""
    config = c2s.C2SConfig(spatial=c2s.PowerLaw(1392.95, 2.4977), delta=0.005, grids=c2s.H3_GRIDS)
    plan = c2s.build_plan(c2s.shifted_sigmas(50, 12.0), c2s.H3_FULL_GRID, config)
    grown = [forward for forward in plan.forwards if forward.grew]
    assert len(grown) == 3
    for forward in grown:
        previous = plan.forwards[forward.index - 1]
        (_, h0, w0), (_, h1, w1) = previous.grid, forward.grid
        latents = _randn((1, 2, 3, 2 * h0, 2 * w0), forward.index)
        out, aligned = spectral_expand(latents, (2 * h1, 2 * w1), forward.sigma, _gen(0))
        assert out.shape == (1, 2, 3, 2 * h1, 2 * w1)
        assert aligned == pytest.approx(forward.model_sigma, rel=1e-15)
        stage = plan.stages[forward.stage]
        assert stage.entry_sigma == forward.sigma and stage.sigmas[0] == forward.model_sigma


# ------------------------------------------ 2b. Equalised expansion (gain on the carried low block) and its gain tables


def _expand_before_gain_existed(x, new_hw, sigma, noise):
    """``spectral_expand`` as it was before the ``gain`` argument, written out (the round-2 function body)."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    big_h, big_w = int(new_hw[0]), int(new_hw[1])
    coefficients = float(sigma) * noise.to(F64)
    coefficients[..., :h, :w] = dct2(x)
    r = c2s.growth_ratio(h * w, big_h * big_w)
    out = c2s.kappa(float(sigma), r) * idct2(coefficients)
    return out.to(x.dtype), c2s.aligned_sigma(float(sigma), r)


def test_expand_without_gain_is_bit_identical_to_the_old_function():
    for dtype in (torch.float32, F64):
        for small, big, sigma in (
            ((24, 42), (32, 56), 0.8922),
            ((32, 56), (40, 70), 0.8533),
            ((26, 46), (48, 84), 0.7),
        ):
            x = _randn((1, 3, 4, *small), 11).to(dtype)
            noise = _randn((1, 3, 4, *big), 12)
            want, want_sigma = _expand_before_gain_existed(x, big, sigma, noise)
            got, got_sigma = spectral_expand(x, big, sigma, noise=noise)
            assert torch.equal(got, want) and got_sigma == want_sigma and got.dtype == dtype
            again, again_sigma = spectral_expand(x, big, sigma, noise=noise, gain=None, gain_generator=_gen(5))
            assert torch.equal(again, want) and again_sigma == want_sigma
            # the generator path draws the same single array as before
            drawn = torch.randn((1, 3, 4, *big), generator=_gen(7), dtype=F64)
            from_generator, _ = spectral_expand(x, big, sigma, _gen(7))
            assert torch.equal(from_generator, _expand_before_gain_existed(x, big, sigma, drawn)[0])


def test_a_gain_of_ones_changes_nothing():
    x = _randn((1, 3, 4, 24, 42), 13).to(torch.float32)
    noise = _randn((1, 3, 4, 40, 70), 14)
    plain, plain_sigma = spectral_expand(x, (40, 70), 0.9, noise=noise)
    ones, ones_sigma = spectral_expand(x, (40, 70), 0.9, noise=noise, gain=torch.ones(24, 42), gain_generator=_gen(1))
    assert torch.equal(ones, plain) and ones_sigma == plain_sigma
    per_channel, _ = spectral_expand(
        x, (40, 70), 0.9, noise=noise, gain=torch.ones(3, 1, 24, 42), gain_noise=_randn((1, 3, 4, 24, 42), 2)
    )
    assert torch.equal(per_channel, plain)


def test_gain_scales_the_carried_coefficient_and_adds_the_missing_noise():
    small, big, sigma = (24, 42), (48, 84), 0.85
    x = _randn((2, 3, 2, *small), 15)
    noise = _randn((2, 3, 2, *big), 16)
    fresh = _randn((2, 3, 2, *small), 17)
    gain = taper_gain(*small, 0.5) * 0.9
    got, aligned = spectral_expand(x, big, sigma, noise=noise, gain=gain, gain_noise=fresh)
    r = 2.0
    kappa = r / (1 + (r - 1) * sigma)
    assert aligned == pytest.approx(kappa * sigma, rel=1e-15)  # the gain does not move the aligned sigma
    coefficients = dct2(got) / kappa
    low = dct2(x)
    want_low = gain * low + sigma * torch.sqrt(1 - gain * gain) * fresh
    assert float((coefficients[..., :24, :42] - want_low).abs().max()) < 1e-12
    outside = coefficients.clone()
    outside[..., :24, :42] = 0
    want_outside = sigma * noise.clone()
    want_outside[..., :24, :42] = 0
    assert float((outside - want_outside).abs().max()) < 1e-12
    # a channel-wise gain broadcasts
    by_channel = torch.stack([gain, gain * 0.5, torch.ones_like(gain)]).unsqueeze(1)  # (3, 1, h, w)
    got_c, _ = spectral_expand(x, big, sigma, noise=noise, gain=by_channel, gain_noise=fresh)
    low_c = (dct2(got_c) / kappa)[..., :24, :42]
    assert float((low_c[:, 2] - low[:, 2]).abs().max()) < 1e-12
    assert (
        float(
            (low_c[:, 1] - (0.5 * gain * low[:, 1] + sigma * torch.sqrt(1 - 0.25 * gain * gain) * fresh[:, 1]))
            .abs()
            .max()
        )
        < 1e-12
    )


def test_gain_keeps_the_noise_white_and_scales_only_the_signal():
    small, big, sigma = (24, 42), (32, 56), 0.9
    lead = (1, 16, 16)
    gain = equal_gain(*small, torch.linspace(2.0, 1.0, 12), torch.full((16,), 16 / 9), 16 / 9) * taper_gain(
        *small, 0.75
    )
    assert 0.0 <= float(gain.min()) < 0.2 and float(gain.max()) == 1.0
    # pure noise in: every coefficient of the output is noise of level sigma~, whatever the gain
    n_small = _randn((*lead, *small), 18)
    out, aligned = spectral_expand(sigma * n_small, big, sigma, _gen(19), gain=gain, gain_generator=_gen(20))
    coefficients = dct2(out)
    per_coefficient = coefficients.pow(2).mean(dim=(0, 1, 2)).sqrt()  # RMS over 256 slices, [H2, W2]
    assert float((per_coefficient / aligned - 1).abs().max()) < 0.25
    assert float(coefficients.std()) == pytest.approx(aligned, rel=0.01)
    assert float(coefficients[..., :24, :42].std()) == pytest.approx(aligned, rel=0.01)
    # pure signal in: the carried block is the signal times the gain (plus the added noise, removed here)
    x0 = _randn((*lead, *small), 21)
    fresh = _randn((*lead, *small), 22)
    r = math.sqrt(32 * 56 / (24 * 42))
    kappa = r / (1 + (r - 1) * sigma)
    out, _ = spectral_expand((1 - sigma) * x0, big, sigma, _gen(19), gain=gain, gain_noise=fresh)
    low = dct2(out)[..., :24, :42] / kappa - sigma * torch.sqrt(1 - gain * gain) * fresh
    assert float((low - gain * (1 - sigma) * dct2(x0)).abs().max()) < 1e-12


def test_gain_noise_is_seeded_and_arguments_are_checked(expect_error):
    x = _randn((1, 2, 3, 24, 42), 23).to(torch.float32)
    noise = _randn((1, 2, 3, 32, 56), 24)
    gain = taper_gain(24, 42, 0.5)
    a, _ = spectral_expand(x, (32, 56), 0.9, noise=noise, gain=gain, gain_generator=_gen(20029))
    b, _ = spectral_expand(x, (32, 56), 0.9, noise=noise, gain=gain, gain_generator=_gen(20029))
    c, _ = spectral_expand(x, (32, 56), 0.9, noise=noise, gain=gain, gain_generator=_gen(20030))
    assert torch.equal(a, b) and not torch.equal(a, c)
    drawn = torch.randn((1, 2, 3, 24, 42), generator=_gen(20029), dtype=F64)  # ONE call of the carried block's shape
    explicit, _ = spectral_expand(x, (32, 56), 0.9, noise=noise, gain=gain, gain_noise=drawn)
    assert torch.equal(a, explicit)
    with expect_error(ValueError, None):
        spectral_expand(x, (32, 56), 0.9, noise=noise, gain=gain)  # no generator for the added noise
    with expect_error(ValueError, None):
        spectral_expand(x, (32, 56), 0.9, noise=noise, gain=torch.ones(32, 56), gain_generator=_gen(0))  # wrong block
    with expect_error(ValueError, None):
        spectral_expand(x, (32, 56), 0.9, noise=noise, gain=1.2 * torch.ones(24, 42), gain_generator=_gen(0))
    with expect_error(ValueError, None):
        spectral_expand(x, (32, 56), 0.9, noise=noise, gain=-0.1 * torch.ones(24, 42), gain_generator=_gen(0))
    with expect_error(ValueError, None):
        spectral_expand(x, (32, 56), 0.9, noise=noise, gain=gain, gain_noise=torch.zeros(24, 42))


def test_dct_radial_frequency_is_cycles_per_short_side():
    for height, width in ((24, 42), (32, 56), (26, 46), (48, 84), (42, 24)):
        w = dct_radial_frequency(height, width)
        assert w.shape == (height, width) and w.dtype == F64 and float(w[0, 0]) == 0.0
        short = min(height, width)
        for ky, kx in ((0, 1), (1, 0), (3, 5), (height - 1, width - 1)):
            want = math.sqrt((ky / 2 * short / height) ** 2 + (kx / 2 * short / width) ** 2)
            assert float(w[ky, kx]) == pytest.approx(want, rel=1e-14, abs=1e-15)
    w = dct_radial_frequency(24, 42)
    assert float(w[2, 0]) == pytest.approx(1.0) and float(w[23, 0]) == pytest.approx(11.5)  # ky / 2
    assert float(w[0, 41]) == pytest.approx(41 / 2 * 24 / 42)  # kx / 2 * H / W: just under the Nyquist limit 12
    assert float(w[23, 41]) > 12  # the corner of the block lies beyond the Nyquist limit
    # a DCT basis function sits in the radial bin of the spectrum tool with the same frequency
    plane = torch.zeros(24, 42, dtype=F64)
    plane[10, 0] = 1.0
    freqs, power = spatial_power_spectrum(idct2(plane).reshape(1, 24, 42))
    assert int(freqs[int(power.argmax())]) == 5


def test_taper_gain_rolls_off_between_rho_and_the_nyquist_limit(expect_error):
    for (height, width), rho in (((24, 42), 0.75), ((24, 42), 0.5), ((40, 70), 0.75), ((26, 46), 0.6)):
        gain = taper_gain(height, width, rho)
        w = dct_radial_frequency(height, width)
        nyquist = min(height, width) / 2
        assert gain.shape == (height, width) and float(gain[0, 0]) == 1.0
        assert bool((gain[w <= rho * nyquist] == 1.0).all())
        assert bool((gain[w >= nyquist] < 1e-30).all())
        inside = (w > rho * nyquist) & (w < nyquist)
        want = torch.cos(0.5 * math.pi * (w[inside] - rho * nyquist) / (nyquist - rho * nyquist)) ** 2
        assert torch.allclose(gain[inside], want, atol=1e-15, rtol=0)
        order = torch.argsort(w.flatten())
        assert bool((gain.flatten()[order].diff() <= 1e-15).all())  # never rises with frequency
    half = taper_gain(24, 42, 0.5)
    assert float(half[18, 0]) == pytest.approx(0.5)  # w = 9: halfway between 6 and 12, cos^2(pi / 4)
    hard = taper_gain(24, 42, 1.0)
    assert set(hard.unique().tolist()) == {0.0, 1.0} and float(hard[23, 0]) == 1.0 and float(hard[23, 41]) == 0.0
    with expect_error(ValueError, None):
        taper_gain(24, 42, 0.0)
    with expect_error(ValueError, None):
        taper_gain(24, 42, 1.1)


def test_equal_gain_follows_the_measured_ratio(expect_error):
    height, width, area_ratio = 24, 42, 4.0
    target = torch.tensor([40.0 * f ** (-2.0) for f in range(1, 25)], dtype=F64)  # the large grid's spectrum
    premise = target[:12] / area_ratio
    # SPEED's premise holds: nothing to do
    assert bool((equal_gain(height, width, premise, target, area_ratio) == 1.0).all())
    # the small grid has `excess` times the premise: the gain is 1 / sqrt(excess) at the integer frequencies
    excess = torch.tensor([0.7, 0.8, 1.0, 1.2, 1.2, 1.3, 1.5, 1.6, 1.6, 1.8, 1.7, 1.9], dtype=F64)
    gain = equal_gain(height, width, premise * excess, target, area_ratio)
    assert gain.shape == (24, 42) and float(gain[0, 0]) == 1.0 and float(gain.max()) == 1.0 and float(gain.min()) > 0.7
    for frequency in range(1, 12):
        want = min(1.0, 1 / math.sqrt(float(excess[frequency - 1])))
        assert float(gain[2 * frequency, 0]) == pytest.approx(want, rel=1e-12)  # DCT row 2 w is w cycles per side
    # between two bins: the ratio is interpolated in log space (the geometric mean at the midpoint)
    assert float(gain[13, 0]) == pytest.approx(float(excess[5] * excess[6]) ** -0.25, rel=1e-12)  # w = 6.5
    assert float(gain[7, 0]) == pytest.approx(1.2**-0.25, rel=1e-12)  # w = 3.5, between excess 1.0 and 1.2
    assert float(gain[1, 0]) == 1.0 and float(gain[0, 1]) == 1.0  # below frequency 1: the first bin's value
    # where the small grid has less than the premise the gain stays 1 (never above)
    assert float(gain[2, 0]) == 1.0 and float(gain[4, 0]) == 1.0 and float(gain[3, 0]) == 1.0
    # beyond the last source bin (the corners): the last bin's value
    assert float(gain[23, 41]) == pytest.approx(1 / math.sqrt(1.9), rel=1e-12)
    # the scaled carried power is the target's at every bin where the gain is below 1
    for frequency in range(4, 12):
        carried = float(gain[2 * frequency, 0]) ** 2 * float(premise[frequency - 1] * excess[frequency - 1])
        assert carried * area_ratio == pytest.approx(float(target[frequency - 1]), rel=1e-12)
    with expect_error(ValueError, None):
        equal_gain(24, 42, premise, target[:8], area_ratio)  # the target must cover the source's bins
    with expect_error(ValueError, None):
        equal_gain(24, 42, -premise, target, area_ratio)
    with expect_error(ValueError, None):
        equal_gain(24, 42, premise, target, 0.0)


def test_handover_gain_kinds(expect_error):
    source = torch.tensor([3.0 / f for f in range(1, 13)], dtype=F64)
    target = torch.tensor([4.0 / f for f in range(1, 17)], dtype=F64)
    assert HANDOVER_GAINS == ("none", "equal", "taper", "equal+taper")
    assert handover_gain("none", (24, 42), (32, 56)) is None
    taper = handover_gain("taper", (24, 42), (32, 56), rho=0.5)
    assert torch.equal(taper, taper_gain(24, 42, 0.5))
    equal = handover_gain("equal", (24, 42), (32, 56), source_power=source, target_power=target)
    assert torch.equal(equal, equal_gain(24, 42, source, target, 32 * 56 / (24 * 42)))
    assert float(equal[4, 0]) == pytest.approx(math.sqrt(4.0 / 3.0 / (16 / 9)), rel=1e-12)  # 0.866
    both = handover_gain("equal+taper", (24, 42), (32, 56), rho=0.5, source_power=source, target_power=target)
    assert torch.equal(both, equal * taper)
    with expect_error(ValueError, None):
        handover_gain("equal", (24, 42), (32, 56))  # no spectra
    with expect_error(ValueError, None):
        handover_gain("sharpen", (24, 42), (32, 56))


# -------------------------------------- 2c. Catch-up of the new coefficients after the first forward on the larger grid


def test_band_catchup_puts_the_new_coefficients_on_the_straight_path():
    small, big, sigma = (24, 42), (48, 84), 0.8125
    lead = (1, 3, 2)
    x0_big = _randn((*lead, *big), 31)  # the picture the "model" aims at, all frequencies
    unit = _randn((*lead, *big), 32)  # unit noise coefficients of the big grid
    x0_small = spectral_resize(x0_big, small)
    state_small = (1 - sigma) * x0_small + sigma * idct2(unit[..., :24, :42])
    before, aligned = spectral_expand(state_small, big, sigma, noise=unit)
    noise_big = idct2(unit)
    # a model with a straight path: it knows the noise and aims at x0_big in every coefficient
    velocity = noise_big - x0_big
    sigma_next = 0.7955
    after = before + (sigma_next - aligned) * velocity  # one Euler step
    # without the catch-up the new coefficients hold only (aligned - sigma_next) of the picture
    euler = dct2(after)
    picture = dct2(x0_big)
    new = torch.ones(big, dtype=torch.bool)
    new[:24, :42] = False
    assert (
        float(
            (euler[..., new] - (sigma_next * unit[..., new] + (aligned - sigma_next) * picture[..., new])).abs().max()
        )
        < 1e-12
    )
    caught = band_catchup(before, after, small, aligned, sigma_next, unit)
    coefficients = dct2(caught)
    # new coefficients: exactly on the path sigma * noise + (1 - sigma) * x0
    assert (
        float(
            (coefficients[..., new] - (sigma_next * unit[..., new] + (1 - sigma_next) * picture[..., new])).abs().max()
        )
        < 1e-10
    )
    # the carried block is the Euler result, untouched
    assert float((coefficients[..., :24, :42] - euler[..., :24, :42]).abs().max()) < 1e-12
    # the whole state is now on the path of the low-passed-then-completed picture: (1 - s) x0 + s noise
    assert float((caught - ((1 - sigma_next) * x0_big + sigma_next * noise_big)).abs().max()) < 1e-10
    # strength 0 is the Euler result; strength in between is in between
    assert (
        float((band_catchup(before, after, small, aligned, sigma_next, unit, strength=0.0) - after).abs().max()) < 1e-12
    )
    half = dct2(band_catchup(before, after, small, aligned, sigma_next, unit, strength=0.5))
    want_half = sigma_next * unit[..., new] + ((aligned - sigma_next) + 0.5 * (1 - aligned)) * picture[..., new]
    assert float((half[..., new] - want_half).abs().max()) < 1e-10
    # float32 in, float32 out
    out32 = band_catchup(before.float(), after.float(), small, aligned, sigma_next, unit)
    assert out32.dtype == torch.float32 and float((out32.double() - caught).abs().max()) < 1e-3


def test_band_catchup_all_rebuilds_the_state_from_the_aim_and_the_known_noise(expect_error):
    small, big, sigma, sigma_next = (24, 42), (32, 56), 0.8125, 0.7955
    lead = (1, 3, 2)
    unit = _randn((*lead, *big), 41)
    carried = _randn((*lead, *small), 42)  # what the smaller grid holds as its picture (any content)
    aim_picture = _randn((*lead, *big), 43)  # what the larger grid's first forward aims at, every coefficient
    state_small = (1 - sigma) * carried + sigma * idct2(unit[..., :24, :42])
    before, aligned = spectral_expand(state_small, big, sigma, noise=unit)
    noise_big = idct2(unit)
    after = before + (sigma_next - aligned) * (noise_big - aim_picture)  # one Euler step toward the aim
    rebuilt = band_catchup(before, after, small, aligned, sigma_next, unit, band="all")
    # nothing of `carried` is left: the state is the aim picture with the known noise
    assert float((rebuilt - ((1 - sigma_next) * aim_picture + sigma_next * noise_big)).abs().max()) < 1e-10
    # band "new" keeps the Euler result in the carried block, which still holds the carried picture
    new_only = dct2(band_catchup(before, after, small, aligned, sigma_next, unit))
    assert float((new_only[..., :24, :42] - dct2(after)[..., :24, :42]).abs().max()) < 1e-12
    assert float((new_only[..., :24, :42] - dct2(rebuilt)[..., :24, :42]).abs().max()) > 1e-2
    outside = torch.ones(big, dtype=torch.bool)
    outside[:24, :42] = False
    assert float((new_only[..., outside] - dct2(rebuilt)[..., outside]).abs().max()) < 1e-10
    # strength blends the Euler result and the rebuilt state
    half = band_catchup(before, after, small, aligned, sigma_next, unit, strength=0.5, band="all")
    assert float((half - 0.5 * (after + rebuilt)).abs().max()) < 1e-10
    assert (
        float(
            (band_catchup(before, after, small, aligned, sigma_next, unit, strength=0.0, band="all") - after)
            .abs()
            .max()
        )
        < 1e-12
    )
    with expect_error(ValueError, None):
        band_catchup(before, after, small, aligned, sigma_next, unit, band="low")
    # band "all_x0": the carried block is rebuilt from the forward's x0 prediction, the new coefficients from the aim
    x0_mode = dct2(band_catchup(before, after, small, aligned, sigma_next, unit, band="all_x0"))
    assert float((x0_mode[..., outside] - dct2(rebuilt)[..., outside]).abs().max()) < 1e-10
    velocity = (dct2(after) - dct2(before)) / (sigma_next - aligned)
    prediction = dct2(before) - aligned * velocity
    want_low = sigma_next * unit[..., :24, :42] + (1 - sigma_next) * prediction[..., :24, :42]
    assert float((x0_mode[..., :24, :42] - want_low).abs().max()) < 1e-10
    # the prediction is aligned * aim + (1 - aligned) * (what the block carried), so it lies between the two
    carried_big = dct2(before)[..., :24, :42] - aligned * unit[..., :24, :42]  # (1 - aligned) * carried picture
    aim_low = dct2(aim_picture)[..., :24, :42]
    assert float((prediction[..., :24, :42] - (aligned * aim_low + carried_big)).abs().max()) < 1e-10


def test_band_catchup_argument_checks(expect_error):
    x = _randn((1, 2, 2, 32, 56), 33)
    unit = _randn((1, 2, 2, 32, 56), 34)
    with expect_error(ValueError, None):
        band_catchup(x, x[..., :30, :], (24, 42), 0.9, 0.8, unit)  # shapes differ
    with expect_error(ValueError, None):
        band_catchup(x, x, (32, 56), 0.9, 0.8, unit)  # the carried block is the whole grid: nothing is new
    with expect_error(ValueError, None):
        band_catchup(x, x, (24, 42), 0.8, 0.9, unit)  # sigma must go down
    with expect_error(ValueError, None):
        band_catchup(x, x, (24, 42), 0.9, 0.8, unit, strength=1.5)
    with expect_error(ValueError, None):
        band_catchup(x, x, (24, 42), 0.9, 0.8, unit[..., :24, :42])


# ------------------------------------------------------------------------- 3. Noise-free resize and the frequency units


def test_resize_keeps_a_constant_and_round_trips(expect_error):
    constant = torch.full((2, 3, 24, 42), 3.0, dtype=F64)
    for hw in ((48, 84), (12, 21), (40, 70), (24, 84), (48, 21), (7, 5)):
        out = spectral_resize(constant, hw)
        assert out.shape == (2, 3, *hw)
        assert float((out - 3.0).abs().max()) < 1e-12
    x = _randn((2, 3, 24, 42), 13)
    for hw in ((48, 84), (40, 70), (24, 84), (25, 42)):
        up = spectral_resize(x, hw)
        r = math.sqrt(hw[0] * hw[1] / (24 * 42))
        spectrum = dct2(up)
        # growing adds nothing (new coefficients are zero) and loses nothing (old ones times r)
        assert float((spectrum[..., :24, :42] - r * dct2(x)).abs().max()) < 1e-11
        spectrum[..., :24, :42] = 0
        assert float(spectrum.abs().max()) < 1e-11
        assert float((spectral_resize(up, (24, 42)) - x).abs().max()) < 1e-12
        assert float(up.pow(2).mean()) == pytest.approx(float(x.pow(2).mean()), rel=1e-12)  # same picture
    # shrinking drops what the small grid cannot hold; doing it twice changes nothing more
    down = spectral_resize(x, (12, 21))
    assert float((spectral_resize(spectral_resize(down, (24, 42)), (12, 21)) - down).abs().max()) < 1e-12
    assert float(down.pow(2).mean()) < float(x.pow(2).mean())
    assert spectral_resize(x.float(), (12, 21)).dtype == torch.float32
    with expect_error(ValueError, None):
        spectral_resize(x, (0, 21))


def test_radial_bins_are_cycles_per_short_side():
    bins = radial_bin_index(48, 84)
    assert bins.shape == (48, 84) and bins.dtype == torch.int64
    assert int(bins[0, 0]) == 0
    assert int(bins[5, 0]) == 5 and int(bins[-5, 0]) == 5 and int(bins[24, 0]) == 24  # down the short side
    assert int(bins[0, 7]) == 4 and int(bins[0, -7]) == 4  # 7 cycles per width (84) = 4 per short side (48)
    assert int(bins[0, 42]) == 24  # the long side's Nyquist is the same physical frequency
    assert int(bins[3, 7]) == 5  # sqrt(3^2 + 4^2)
    assert torch.bincount(bins.reshape(-1))[:6].tolist() == [1, 10, 26, 34, 40, 58]
    square = radial_bin_index(8, 8)
    assert int(square[1, 1]) == 1 and int(square[2, 2]) == 3 and int(square[4, 4]) == 6
    assert torch.equal(radial_bin_index(84, 48), bins.T)  # portrait: the same, turned


def test_plane_waves_land_in_their_bin():
    height, width = 48, 84
    y = torch.arange(height, dtype=F64).unsqueeze(1).expand(height, width)
    x = torch.arange(width, dtype=F64).unsqueeze(0).expand(height, width)
    counts = torch.bincount(radial_bin_index(height, width).reshape(-1))[1:25].to(F64)
    waves = [
        (torch.cos(2 * math.pi * 5 * y / height), 5),  # 5 cycles down the short side
        (torch.cos(2 * math.pi * 7 * x / width), 4),  # 7 cycles across the width = 4 per short side
        (torch.cos(2 * math.pi * (3 * y / height + 7 * x / width)), 5),  # diagonal
    ]
    for wave, expected_bin in waves:
        freqs, power = spatial_power_spectrum((wave + 2.5).reshape(1, 1, 1, height, width))
        assert freqs.tolist() == [float(k) for k in range(1, 25)]
        energy = power * counts
        assert float(energy[expected_bin - 1]) == pytest.approx(height * width / 2, rel=1e-9)  # all of it
        energy[expected_bin - 1] = 0
        assert float(energy.abs().max()) < 1e-6


def test_a_token_grid_of_short_side_h_holds_frequencies_up_to_h():
    """Latents of the 12 x 21 token grid (24 x 42 latents), shown on the full 48 x 84 grid: unit white noise
    there has power r^2 = 4 per coefficient below frequency 12 and nothing well above it. (The low band is a
    rectangle, so its corners reach radius 12 * sqrt(2) = 17.)"""
    small = _randn((1, 8, 16, 24, 42), 21)
    freqs, power = spatial_power_spectrum(spectral_resize(small, (48, 84)))
    assert freqs.tolist() == [float(k) for k in range(1, 25)]
    assert float(power[:10].mean()) == pytest.approx(4.0, rel=0.1)  # bins 1..10: well inside
    assert float(power[:10].min()) > 3.0
    assert float(power[18:].max()) < 0.2  # bins 19..24: outside even the corners; only leakage is left
    assert float(power[11]) > 5 * float(power[18])  # the edge is between them


# ------------------------------------------------------------------------ 4. Spectrum measurement and the power-law fit


def test_white_noise_has_unit_power_in_every_bin():
    freqs, power = spatial_power_spectrum(_randn((2, 8, 16, 48, 84), 7))
    assert freqs.dtype == F64 and power.dtype == F64
    assert freqs.tolist() == [float(k) for k in range(1, 25)]  # 1 .. Nyquist of the short side
    assert float((power - 1).abs().max()) < 0.05
    assert float(power.mean()) == pytest.approx(1.0, abs=0.01)

    freqs, power = temporal_power_spectrum(_randn((2, 8, 107, 24, 42), 8))
    assert freqs.tolist() == [float(v) for v in range(1, 54)]  # 107 frames: 1 .. 53 cycles per clip
    assert float((power - 1).abs().max()) < 0.05
    freqs, power = temporal_power_spectrum(_randn((2, 8, 20, 24, 42), 9))
    assert freqs.tolist() == [float(v) for v in range(1, 11)]  # even count: the last bin is Nyquist itself
    assert float((power - 1).abs().max()) < 0.05


def test_spectrum_scaling_centring_and_chunking(expect_error):
    x = _randn((2, 3, 5, 24, 42), 10)
    _, power = spatial_power_spectrum(x)
    assert torch.allclose(spatial_power_spectrum(3.0 * x)[1], 9.0 * power, rtol=1e-12)
    assert torch.allclose(spatial_power_spectrum(x + 4.0)[1], power, rtol=1e-9)  # an offset is the zero frequency
    assert torch.allclose(spatial_power_spectrum(x, chunk=1)[1], power, rtol=1e-12)
    assert torch.allclose(spatial_power_spectrum(x, chunk=7)[1], power, rtol=1e-12)
    assert torch.allclose(spatial_power_spectrum(x.float())[1], power, rtol=1e-5)
    per_clip = torch.stack([spatial_power_spectrum(x[i : i + 1])[1] for i in range(2)]).mean(dim=0)
    assert torch.allclose(per_clip, power, rtol=1e-12)  # more clips: average the per-batch results
    assert torch.allclose(spatial_power_spectrum(x.reshape(-1, 24, 42))[1], power, rtol=1e-12)

    freqs, power_t = temporal_power_spectrum(x)
    assert freqs.tolist() == [1.0, 2.0]  # 5 frames
    assert torch.allclose(temporal_power_spectrum(3.0 * x + 4.0)[1], 9.0 * power_t, rtol=1e-9)
    assert torch.allclose(temporal_power_spectrum(x, chunk=1)[1], power_t, rtol=1e-12)
    assert torch.allclose(temporal_power_spectrum(x.transpose(2, 4), time_dim=4)[1], power_t, rtol=1e-12)
    with expect_error(ValueError, None):
        temporal_power_spectrum(x, time_dim=0)
    with expect_error(ValueError, None):
        spatial_power_spectrum(torch.zeros(4, 1, 1))


def _radius(height, width):
    short = min(height, width)
    ky = torch.fft.fftfreq(height, d=1.0 / height, dtype=F64) * (short / height)
    kx = torch.fft.fftfreq(width, d=1.0 / width, dtype=F64) * (short / width)
    return torch.sqrt(ky.unsqueeze(1) ** 2 + kx.unsqueeze(0) ** 2)


def _power_law_field(shape, A, beta, seed, per_bin):
    """Real Gaussian field whose orthonormal-FFT power is ``A * rho**(-beta)``: ``rho`` the physical radius
    in cycles per short side, or (``per_bin``) that radius rounded to its integer bin."""
    rho = _radius(*shape[-2:])
    if per_bin:
        rho = torch.floor(rho + 0.5)
    amplitude = torch.zeros_like(rho)
    amplitude[rho > 0] = torch.sqrt(A * rho[rho > 0] ** (-beta))
    white = torch.fft.fft2(_randn(shape, seed), norm="ortho")
    return torch.fft.ifft2(white * amplitude, norm="ortho").real


POWER_LAWS = [(1392.95, 2.4977), (698.33, 1.48), (11.01, 1.89)]  # the paper's three spatial fits (Table S1)


@pytest.mark.parametrize(("A", "beta"), POWER_LAWS)
def test_power_law_constant_per_bin_is_recovered(A, beta):
    """A field whose power is ``A * k**(-beta)`` in every coefficient of bin ``k``: the estimator gives A and
    beta back, up to the sampling noise of 256 slices."""
    field = _power_law_field((2, 8, 16, 48, 84), A, beta, 1234, per_bin=True)
    fit = fit_power_law(*spatial_power_spectrum(field))
    assert fit.A == pytest.approx(A, rel=0.03)
    assert fit.beta == pytest.approx(beta, rel=0.01)
    assert fit.r2 > 0.9999


@pytest.mark.parametrize(("A", "beta"), POWER_LAWS)
def test_power_law_continuous_in_radius_has_a_known_bias(A, beta):
    """A field whose power follows the law at every coefficient's own radius. Integer bins average the law
    over radii k - 0.5 .. k + 0.5, which lifts the low bins (bin 1 holds radii 0.57 to 1.15 on a 48 x 84
    grid). Fitted from frequency 1, beta comes out up to 2.5 % high and A up to 15 % high; from frequency 3
    both are within a few percent."""
    field = _power_law_field((2, 8, 16, 48, 84), A, beta, 1234, per_bin=False)
    freqs, power = spatial_power_spectrum(field)
    from_one = fit_power_law(freqs, power)
    assert 0.0 < from_one.beta / beta - 1 < 0.025
    assert 0.0 < from_one.A / A - 1 < 0.15
    assert from_one.r2 > 0.999
    from_three = fit_power_law(freqs, power, w_min=3)
    assert from_three.beta == pytest.approx(beta, rel=0.01)
    assert from_three.A == pytest.approx(A, rel=0.06)
    # where the schedule reads the law (the token grids, frequencies 12 to 24) the two fits agree with it
    for w in (12.0, 16.0, 20.0, 24.0):
        truth = A * w ** (-beta)
        assert from_one.A * w ** (-from_one.beta) == pytest.approx(truth, rel=0.06)
        assert from_three.A * w ** (-from_three.beta) == pytest.approx(truth, rel=0.06)


@pytest.mark.parametrize(("A", "beta"), [(9.9623, 1.1262), (12.45, 0.88)])  # the paper's temporal fits
def test_temporal_power_law_is_recovered(A, beta):
    shape = (2, 8, 107, 12, 21)
    v = torch.fft.fftfreq(107, d=1.0 / 107, dtype=F64).abs()
    amplitude = torch.zeros_like(v)
    amplitude[v > 0] = torch.sqrt(A * v[v > 0] ** (-beta))
    white = torch.fft.fft(_randn(shape, 77), dim=2, norm="ortho")
    series = torch.fft.ifft(white * amplitude.view(1, 1, 107, 1, 1), dim=2, norm="ortho").real
    freqs, power = temporal_power_spectrum(series)
    fit = fit_power_law(freqs, power)
    assert fit.A == pytest.approx(A, rel=0.03)
    assert fit.beta == pytest.approx(beta, rel=0.02)
    assert fit.r2 > 0.999


def test_fit_power_law_is_exact_on_a_power_law(expect_error):
    freqs = torch.arange(1, 25, dtype=F64)
    fit = fit_power_law(freqs, 1392.95 * freqs**-2.4977)
    A, beta, r2 = fit  # unpacks as (A, beta, R^2)
    assert A == pytest.approx(1392.95, rel=1e-12) and beta == pytest.approx(2.4977, rel=1e-12)
    assert r2 == pytest.approx(1.0, abs=1e-12)
    # plain lists work, and the range can be cut on both sides
    listed = list(range(1, 11))
    power = [100.0 * f**-2.0 for f in listed]
    power[0] *= 5.0  # spoil frequency 1 only
    assert abs(fit_power_law(listed, power).beta - 2.0) > 0.1
    cut = fit_power_law(listed, power, w_min=2)
    assert cut.A == pytest.approx(100.0, rel=1e-12) and cut.beta == pytest.approx(2.0, rel=1e-12)
    power[9] *= 5.0
    assert fit_power_law(listed, power, w_min=2, w_max=9).beta == pytest.approx(2.0, rel=1e-12)
    with expect_error(ValueError, None):
        fit_power_law([1, 2, 3], [1.0, 0.5])
    with expect_error(ValueError, None):
        fit_power_law([1, 2, 3], [1.0, 0.5, 0.2], w_min=3)
    with expect_error(ValueError, None):
        fit_power_law([2, 2], [1.0, 0.5])


def test_fit_reproduces_the_authors_constants():
    """The page's measured mean spectra, fitted in log-log space from frequency 1 to the listed Nyquist index
    with equal weights, give the page's (and the paper's Table S1) A and beta. So this is how the authors
    fit; for the video spatial spectrum the range ends at 45, although 66 bins are listed."""
    video = PAGE["video"]
    for law in (video["sp"], video["tm"]):
        freqs = list(range(1, len(law["mean"]) + 1))
        fit = fit_power_law(freqs, law["mean"], w_max=law["nyq"])
        assert fit.A == pytest.approx(law["A"], rel=2e-3)
        assert fit.beta == pytest.approx(law["beta"], abs=5e-4)
    spatial = video["sp"]
    assert (len(spatial["mean"]), spatial["nyq"]) == (66, 45)
    whole = fit_power_law(list(range(1, 67)), spatial["mean"])
    assert abs(whole.beta - spatial["beta"]) > 2e-3  # all 66 bins give another exponent

    image = PAGE["image"]
    fit = fit_power_law(list(range(1, 257)), image["spec_mean"], w_max=image["nyq"])
    assert fit.A == pytest.approx(image["A"], rel=5e-3)
    assert fit.beta == pytest.approx(image["beta"], abs=5e-3)


# ---------------------------------- 5. Clean-part hand-over: a gain on what the smaller grid drew, the noise left alone

CLEAN_CASES = (
    ((24, 42), (32, 56), 0.8922),
    ((32, 56), (40, 70), 0.8533),
    ((24, 42), (48, 84), 0.8125),
    ((26, 46), (48, 84), 0.7),
)


def _coupled_state(lead, small, field, sigma, seed, dtype=F64):
    """A state the coupled pipeline could hold on ``small``: sigma * (noise of that grid) + a clean part."""
    clean = (1 - sigma) * _randn((*lead, *small), seed)
    return (sigma * idct2(field[..., : small[0], : small[1]]) + clean).to(dtype), clean


def test_clean_expand_without_gain_is_the_coupled_expansion_bit_for_bit():
    lead = (1, 3, 4)
    field = _randn((*lead, 48, 84), 50)  # the coupled noise field: DCT of the full-grid noise
    for dtype in (torch.float32, F64):
        for small, big, sigma in CLEAN_CASES:
            x, _ = _coupled_state(lead, small, field, sigma, 51, dtype)
            block = field[..., : big[0], : big[1]]
            want, want_sigma = spectral_expand(x, big, sigma, noise=block)
            got, got_sigma = spectral_expand_clean(x, big, sigma, None, block)
            assert torch.equal(got, want) and got_sigma == want_sigma and got.dtype == dtype
            assert got_sigma == c2s.aligned_sigma(sigma, math.sqrt(big[0] * big[1] / (small[0] * small[1])))


def test_clean_expand_with_a_gain_of_ones_is_the_coupled_expansion_to_float_precision():
    lead = (1, 3, 4)
    field = _randn((*lead, 48, 84), 52)
    worst64 = worst32 = 0.0
    for small, big, sigma in CLEAN_CASES:
        block = field[..., : big[0], : big[1]]
        x, _ = _coupled_state(lead, small, field, sigma, 53)
        want, want_sigma = spectral_expand(x, big, sigma, noise=block)
        z_old = idct2(field[..., : small[0], : small[1]])
        for gain, noise in (
            (torch.ones(small), None),
            (torch.ones(3, *small), None),  # one gain per channel
            (torch.ones(3, 1, *small), None),
            (torch.ones(small), z_old),  # the old noise given in the spatial domain
            (None, z_old),
        ):
            got, got_sigma = spectral_expand_clean(x, big, sigma, noise, block, gain)
            assert got_sigma == want_sigma
            worst64 = max(worst64, float((got - want).abs().max()))
        # float32 state, as the pipeline holds it
        x32 = x.to(torch.float32)
        want32, _ = spectral_expand(x32, big, sigma, noise=block)
        got32, _ = spectral_expand_clean(x32, big, sigma, None, block, torch.ones(3, *small))
        assert got32.dtype == torch.float32
        worst32 = max(worst32, float((got32.double() - want32.double()).abs().max()))
    assert worst64 < 1e-12  # measured about 3e-15
    assert worst32 < 1e-6  # at most one float32 step


def test_clean_expand_is_its_formula_and_never_touches_the_noise():
    lead = (2, 3, 2)
    small, big, sigma = (24, 42), (48, 84), 0.85
    field = _randn((*lead, *big), 54)
    x, clean = _coupled_state(lead, small, field, sigma, 55)
    gain = 2.0 * torch.rand((3, *small), generator=_gen(56), dtype=F64)  # per channel, 0 .. 2: above 1 is allowed
    assert float(gain.max()) > 1.5 and float(gain.min()) < 0.1
    got, aligned = spectral_expand_clean(x, big, sigma, None, field, gain)
    r = 2.0
    kappa = r / (1 + (r - 1) * sigma)
    assert aligned == pytest.approx(kappa * sigma, rel=1e-15)
    padded = torch.zeros((*lead, *big), dtype=F64)
    padded[..., :24, :42] = gain.unsqueeze(1) * dct2(clean)
    want = aligned * idct2(field) + kappa * idct2(padded)
    assert float((got - want).abs().max()) < 1e-12
    # the noise part of the new state is the new grid's noise at exactly sigma~, in EVERY coefficient
    noise_part = dct2(got) - kappa * padded
    assert float((noise_part - aligned * field).abs().max()) < 1e-12
    # pure noise in (no clean part): pure noise out, whatever the gain
    pure, _ = spectral_expand_clean(sigma * idct2(field[..., :24, :42]), big, sigma, None, field, 5.0 * gain)
    assert float((pure - aligned * idct2(field)).abs().max()) < 1e-12
    # a clean picture: (1 - sigma) x0 becomes (1 - sigma~) times the gained picture on the large grid
    x0 = clean / (1 - sigma)
    low = (dct2(got) - aligned * field)[..., :24, :42]
    assert float((low - (1 - aligned) * r * gain.unsqueeze(1) * dct2(x0)).abs().max()) < 1e-12
    # z_old that is NOT the low block of the new noise (another run's noise): the formula as written
    other = _randn((*lead, *small), 57)
    got_other, _ = spectral_expand_clean(x, big, sigma, other, field, gain)
    padded_other = torch.zeros((*lead, *big), dtype=F64)
    padded_other[..., :24, :42] = gain.unsqueeze(1) * dct2(x - sigma * other)
    assert float((got_other - (aligned * idct2(field) + kappa * idct2(padded_other))).abs().max()) < 1e-12


def test_clean_expand_drops_or_moves_the_top_lines():
    lead = (1, 2, 3)
    small, big, sigma = (24, 42), (48, 84), 0.8
    field = _randn((*lead, *big), 58)
    x, clean = _coupled_state(lead, small, field, sigma, 59)
    r = 2.0
    kappa = r / (1 + (r - 1) * sigma)
    c = dct2(clean)
    gain = 0.5 + torch.rand((2, *small), generator=_gen(60), dtype=F64)
    # drop: gain 0 on the last row and the last column: those coefficients are pure noise on the new grid
    dropped = drop_top(gain, 1, 1)
    assert float(dropped[:, 23, :].abs().max()) == 0.0 and float(dropped[:, :, 41].abs().max()) == 0.0
    assert torch.equal(dropped[:, :23, :41], gain[:, :23, :41]) and float(gain[:, 23].min()) > 0  # a copy
    got, aligned = spectral_expand_clean(x, big, sigma, None, field, dropped)
    picture = dct2(got) - aligned * field  # the clean part of the new state, coefficient domain
    assert float(picture[..., 23, :].abs().max()) < 1e-12 and float(picture[..., :, 41].abs().max()) < 1e-12
    assert (
        float((picture[..., :23, :41] - kappa * gain.unsqueeze(1)[..., :23, :41] * c[..., :23, :41]).abs().max())
        < 1e-12
    )
    assert float(picture[..., 24:, :].abs().max()) < 1e-12 and float(picture[..., :, 42:].abs().max()) < 1e-12
    # move: row 23 -> row 47, column 41 -> column 83, the corner to the corner, each with its own gain
    move = TopMove(
        1,
        1,
        torch.full((2, 1, 41), 0.8, dtype=F64),
        torch.full((2, 23, 1), 1.5, dtype=F64),
        torch.full((1, 1), 0.3, dtype=F64),
    )
    got, _ = spectral_expand_clean(x, big, sigma, None, field, gain, move=move)
    picture = dct2(got) - aligned * field
    assert (
        float((picture[..., :23, :41] - kappa * gain.unsqueeze(1)[..., :23, :41] * c[..., :23, :41]).abs().max())
        < 1e-12
    )
    assert float((picture[..., 47, :41] - kappa * 0.8 * c[..., 23, :41]).abs().max()) < 1e-12
    assert float((picture[..., :23, 83] - kappa * 1.5 * c[..., :23, 41]).abs().max()) < 1e-12
    assert float((picture[..., 47, 83] - kappa * 0.3 * c[..., 23, 41]).abs().max()) < 1e-12
    rest = picture.clone()
    rest[..., :23, :41] = 0
    rest[..., 47, :41] = 0
    rest[..., :23, 83] = 0
    rest[..., 47, 83] = 0
    assert float(rest.abs().max()) < 1e-12  # nothing else: rows 23..46 and columns 41..82 hold noise only
    # rows only, two of them, no gain given (1): rows 22, 23 -> rows 46, 47
    got, _ = spectral_expand_clean(x, big, sigma, None, field, None, move=TopMove(2, 0))
    picture = dct2(got) - aligned * field
    assert float((picture[..., 46:, :42] - kappa * c[..., 22:, :]).abs().max()) < 1e-12
    assert float(picture[..., 22:46, :].abs().max()) < 1e-12
    # a pattern at the small grid's last DCT row (a row-to-row alternation) is the same alternation after the move
    pattern = torch.zeros((*lead, *small), dtype=F64)
    pattern[..., 23, 0] = 1.0
    state = sigma * idct2(field[..., :24, :42]) + idct2(pattern)
    got, _ = spectral_expand_clean(state, big, sigma, None, field, None, move=TopMove(1, 0))
    moved_picture = got - aligned * idct2(field)
    rows = moved_picture[0, 0, 0, :, 0]
    assert bool((rows[0::2] > 0).all()) and bool((rows[1::2] < 0).all())  # alternates from row to row of the LARGE grid
    wanted = torch.zeros((*lead, *big), dtype=F64)
    wanted[..., 47, 0] = kappa
    assert float((moved_picture - idct2(wanted)).abs().max()) < 1e-12


def test_clean_expand_argument_checks(expect_error):
    x = _randn((1, 2, 3, 24, 42), 61).to(torch.float32)
    field = _randn((1, 2, 3, 32, 56), 62)
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field[..., :24, :42])  # the block is not the new grid's
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, torch.zeros(24, 42), field)  # z_old is not x's shape
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, -0.1 * torch.ones(24, 42))  # negative gain
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, torch.ones(32, 56))  # not the carried block
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, torch.ones(3, 24, 42))  # 3 channels, the state has 2
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, torch.full((24, 42), float("nan")))
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (24, 42), 0.9, None, field[..., :24, :42])  # nothing grows
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 1.2, None, field)
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, move=TopMove(0, 0))
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, move=TopMove(9, 0))  # rows 23..31 would overlap the block
    with expect_error(ValueError, None):
        spectral_expand_clean(x, (32, 56), 0.9, None, field, move=TopMove(1, 1, torch.ones(2, 41)))  # wrong line size
    out, _ = spectral_expand_clean(x, (32, 56), 0.9, None, field, 1.7 * torch.ones(24, 42))  # above 1: fine
    assert out.dtype == torch.float32 and out.shape == (1, 2, 3, 32, 56)
    with expect_error(ValueError, None):
        drop_top(torch.ones(24, 42), 24, 0)


def test_band_catchup_with_a_mask_of_carried_coefficients(expect_error):
    small, big, sigma, sigma_next = (24, 42), (48, 84), 0.8125, 0.7955
    lead = (1, 3, 2)
    unit = _randn((*lead, *big), 63)
    state_small, _ = _coupled_state(lead, small, unit, sigma, 64)
    before, aligned = spectral_expand(state_small, big, sigma, noise=unit)
    aim = _randn((*lead, *big), 65)
    after = before + (sigma_next - aligned) * (idct2(unit) - aim)
    rectangle = torch.zeros(big, dtype=torch.bool)
    rectangle[:24, :42] = True
    for band in ("new", "all", "all_x0"):
        want = band_catchup(before, after, small, aligned, sigma_next, unit, band=band)
        got = band_catchup(before, after, small, aligned, sigma_next, unit, band=band, carried=rectangle)
        assert float((got - want).abs().max()) < 1e-12
        half = band_catchup(before, after, small, aligned, sigma_next, unit, strength=0.5, band=band, carried=rectangle)
        assert (
            float(
                (half - band_catchup(before, after, small, aligned, sigma_next, unit, strength=0.5, band=band))
                .abs()
                .max()
            )
            < 1e-12
        )
    # a moved top row: rows 0..22 and row 47 are carried, row 23 is not
    mask = torch.zeros(big, dtype=torch.bool)
    mask[:23, :42] = True
    mask[47, :42] = True
    got = dct2(band_catchup(before, after, (23, 42), aligned, sigma_next, unit, carried=mask))
    euler = dct2(after)
    assert float((got[..., mask] - euler[..., mask]).abs().max()) < 1e-12  # carried: the Euler result
    on_path = sigma_next * unit + (1 - sigma_next) * dct2(aim)
    assert float((got[..., ~mask] - on_path[..., ~mask]).abs().max()) < 1e-10  # the rest: on the straight path
    assert float((got[..., 23, :42] - euler[..., 23, :42]).abs().max()) > 1e-3
    with expect_error(ValueError, None):
        band_catchup(before, after, small, aligned, sigma_next, unit, carried=torch.ones(big))  # not bool
    with expect_error(ValueError, None):
        band_catchup(before, after, small, aligned, sigma_next, unit, carried=torch.ones((24, 42), dtype=torch.bool))


# ------------------------------------------------------------------------------------------------- 6. The token lattice


def test_token_features_are_an_orthonormal_transform(expect_error):
    assert TOKEN_FEATURES == ("mean", "col", "row", "diag")
    x = _randn((2, 3, 4, 24, 42), 70)
    features = token_features(x)
    assert features.shape == (2, 3, 4, 4, 12, 21) and features.dtype == F64
    assert float((token_features_inverse(features) - x).abs().max()) < 1e-14
    assert float(features.pow(2).sum()) == pytest.approx(float(x.pow(2).sum()), rel=1e-13)
    # the 4 x 4 matrix of one token: rows = features, columns = the cells a b / c d
    cells = torch.eye(4, dtype=F64).reshape(4, 2, 2)
    matrix = token_features(cells)[:, :, 0, 0].T  # [feature, cell]
    assert torch.allclose(matrix @ matrix.T, torch.eye(4, dtype=F64), atol=1e-15, rtol=0)
    want = 0.5 * torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=F64)
    assert torch.equal(matrix, want)
    # white noise in, white noise out: unit variance in every feature, no correlation between features
    noise = _randn((4, 8, 16, 24, 42), 71)
    f = token_features(noise).movedim(-3, 0).reshape(4, -1)
    covariance = f @ f.T / f.shape[1]
    assert float((covariance - torch.eye(4, dtype=F64)).abs().max()) < 0.01
    with expect_error(ValueError, None):
        token_features(torch.zeros(3, 5, 8))
    with expect_error(ValueError, None):
        token_features_inverse(torch.zeros(3, 5, 8))
    assert token_features(torch.zeros(1, 2, 4, 6, dtype=torch.float32)).dtype == F64


def test_token_lift_keeps_a_constant_and_what_is_locked_to_the_token(expect_error):
    small, big = (24, 42), (48, 84)
    r = 2.0
    rows = torch.arange(24, dtype=F64).reshape(24, 1)
    cols = torch.arange(42, dtype=F64).reshape(1, 42)
    big_rows = torch.arange(48, dtype=F64).reshape(48, 1)
    big_cols = torch.arange(84, dtype=F64).reshape(1, 84)
    constant = torch.full(small, 3.0, dtype=F64)
    assert float((token_lift(constant, big) - 3.0 / r).abs().max()) < 1e-13  # like the coefficient padding: c / r
    # a row-to-row alternation of the small grid is the row-to-row alternation of the large grid
    row_parity = (1 - 2 * (rows % 2)).expand(24, 42) * 0.7
    lifted = token_lift(row_parity, big)
    assert float((lifted - (1 - 2 * (big_rows % 2)).expand(48, 84) * 0.7 / r).abs().max()) < 1e-13
    # ... while the DCT lift leaves it below row 24 of the large grid's 48 (the middle of its band), as a 2-row pattern
    plain = spectral_resize(row_parity, big)
    assert float(dct2(plain)[24:, :].abs().max()) < 1e-12
    # on the DCT plane a frame-wide alternation is column 0, odd rows, with 8 / pi^2 = 81 % of its power on the last row
    plane = dct2(lifted).pow(2)
    assert float(plane[:, 1:].sum()) < 1e-20 and float(plane[0::2, 0].sum()) < 1e-20
    assert float(plane[47, 0] / plane.sum()) == pytest.approx(8 / math.pi**2, abs=2e-3)
    small_plane = dct2(row_parity).pow(2)
    assert float(small_plane[23, 0] / small_plane.sum()) == pytest.approx(8 / math.pi**2, abs=2e-3)
    col_parity = (1 - 2 * (cols % 2)).expand(24, 42) * 0.4
    assert float((token_lift(col_parity, big) - (1 - 2 * (big_cols % 2)).expand(48, 84) * 0.4 / r).abs().max()) < 1e-13
    checker = (1 - 2 * ((rows + cols) % 2)) * 0.2
    assert float((token_lift(checker, big) - (1 - 2 * ((big_rows + big_cols) % 2)) * 0.2 / r).abs().max()) < 1e-13
    # any pattern that is the same in every token
    token = torch.tensor([[0.3, -1.1], [2.0, 0.5]], dtype=F64)
    assert float((token_lift(token.repeat(12, 21), big) - token.repeat(24, 42) / r).abs().max()) < 1e-13
    # non-integer growth too (24x42 -> 40x70, r = 5 / 3)
    assert (
        float(
            (
                token_lift(row_parity, (40, 70))
                - (1 - 2 * (torch.arange(40, dtype=F64).reshape(40, 1) % 2)).expand(40, 70) * 0.7 * 0.6
            )
            .abs()
            .max()
        )
        < 1e-13
    )
    # through the hand-over: a clean part (1 - sigma) * c with any noise becomes (1 - sigma~) * c
    sigma = 0.85
    field = _randn((1, 2, 3, *big), 72)
    state = sigma * idct2(field[..., :24, :42]) + (1 - sigma) * 3.0
    out, aligned = token_expand_clean(state, big, sigma, None, field)
    assert aligned == pytest.approx(c2s.aligned_sigma(sigma, r), rel=1e-15)
    assert float((out - (aligned * idct2(field) + (1 - aligned) * 3.0)).abs().max()) < 1e-12
    state = sigma * idct2(field[..., :24, :42]) + (1 - sigma) * row_parity
    out, _ = token_expand_clean(state, big, sigma, None, field)
    assert (
        float(
            (out - (aligned * idct2(field) + (1 - aligned) * (1 - 2 * (big_rows % 2)).expand(48, 84) * 0.7)).abs().max()
        )
        < 1e-12
    )
    with expect_error(ValueError, None):
        token_lift(torch.zeros(24, 42), (47, 84))
    with expect_error(ValueError, None):
        token_lift(torch.zeros(24, 42), (22, 84))


def test_token_lift_is_an_isometry_and_white_noise_stays_white(expect_error):
    small, big, sigma = (24, 42), (48, 84), 0.9
    lead = (1, 16, 16)
    x = _randn((*lead, *small), 73)
    lifted = token_lift(x, big)
    assert float(lifted.pow(2).sum()) == pytest.approx(float(x.pow(2).sum()), rel=1e-12)  # orthonormal: energy kept
    assert float((token_lift(x, big, torch.ones(4, 12, 21)) - lifted).abs().max()) < 1e-13
    # the expansion with noise: token-feature DCT = the old block, and sigma * noise everywhere else
    noise = _randn((*lead, 4, 24, 42), 74)
    out, aligned = token_expand(x, big, sigma, noise=noise)
    r = 2.0
    kappa = r / (1 + (r - 1) * sigma)
    coefficients = dct2(token_features(out)) / kappa
    assert float((coefficients[..., :12, :21] - dct2(token_features(x))).abs().max()) < 1e-12
    outside = coefficients - sigma * noise
    outside[..., :12, :21] = 0
    assert float(outside.abs().max()) < 1e-12
    # white noise in, white noise out, at the aligned sigma: seen on the LATENT DCT plane and in the latents
    pure, aligned = token_expand(sigma * x, big, sigma, _gen(75))
    assert aligned == pytest.approx(kappa * sigma, rel=1e-15)
    plane = dct2(pure)
    per_coefficient = plane.pow(2).mean(dim=(0, 1, 2)).sqrt()  # RMS over 256 slices, [48, 84]
    assert float((per_coefficient / aligned - 1).abs().max()) < 0.25
    assert float(plane.std()) == pytest.approx(aligned, rel=0.01)
    assert float(pure.std()) == pytest.approx(aligned, rel=0.01)
    neighbours = float((pure[..., :, 1:] * pure[..., :, :-1]).mean()) / aligned**2
    below = float((pure[..., 1:, :] * pure[..., :-1, :]).mean()) / aligned**2
    assert abs(neighbours) < 0.01 and abs(below) < 0.01  # no correlation between neighbouring cells
    again, _ = token_expand(sigma * x, big, sigma, _gen(75))
    assert torch.equal(pure, again)
    with expect_error(ValueError, None):
        token_expand(x, big, sigma)  # no generator
    with expect_error(ValueError, None):
        token_expand(x, big, sigma, noise=torch.zeros(*lead, *big))


def test_token_expand_clean_gains_act_on_the_features_of_the_clean_part(expect_error):
    lead = (1, 3, 2)
    small, big, sigma = (24, 42), (48, 84), 0.8
    field = _randn((*lead, *big), 76)
    x, clean = _coupled_state(lead, small, field, sigma, 77)
    r = 2.0
    kappa = r / (1 + (r - 1) * sigma)
    plain, aligned = token_expand_clean(x, big, sigma, None, field)
    assert float((plain - (aligned * idct2(field) + kappa * token_lift(clean, big))).abs().max()) < 1e-12
    ones, _ = token_expand_clean(x, big, sigma, None, field, torch.ones(3, 4, 1, 1))
    assert float((ones - plain).abs().max()) < 1e-12
    explicit, _ = token_expand_clean(x, big, sigma, idct2(field[..., :24, :42]), field)
    assert float((explicit - plain).abs().max()) < 1e-12
    # pure noise in: pure noise out, whatever the gain (the noise never goes through the token lift)
    pure, _ = token_expand_clean(
        sigma * idct2(field[..., :24, :42]), big, sigma, None, field, 3.0 * torch.ones(4, 12, 21)
    )
    assert float((pure - aligned * idct2(field)).abs().max()) < 1e-12
    # one gain per channel and feature class
    by_class = torch.tensor([[1.0, 0.6, 0.6, 0.6], [1.0, 0.0, 0.0, 0.0], [0.5, 2.0, 1.0, 0.25]], dtype=F64).reshape(
        3, 4, 1, 1
    )
    out, _ = token_expand_clean(x, big, sigma, None, field, by_class)
    picture = token_features((out - aligned * idct2(field)) / kappa)  # features of the lifted clean part
    want = dct2(token_features(clean))
    got = dct2(picture)[..., :12, :21]
    assert float((got - by_class.reshape(3, 1, 4, 1, 1) * want).abs().max()) < 1e-12
    assert float(picture[:, 1, :, 1:].abs().max()) < 1e-12  # channel 1: only the token means cross
    # a full gain over (channel, feature, token row, token column)
    full = 2.0 * torch.rand((3, 4, 12, 21), generator=_gen(78), dtype=F64)
    out, _ = token_expand_clean(x, big, sigma, None, field, full)
    got = dct2(token_features((out - aligned * idct2(field)) / kappa))
    assert float((got[..., :12, :21] - full.unsqueeze(1) * want).abs().max()) < 1e-12
    assert float(got[..., 12:, :].abs().max()) < 1e-12 and float(got[..., :, 21:].abs().max()) < 1e-12
    with expect_error(ValueError, None):
        token_expand_clean(x, big, sigma, None, field, torch.ones(3, 4, 24, 42))
    with expect_error(ValueError, None):
        token_expand_clean(x, big, sigma, None, field, -torch.ones(4, 1, 1))
    with expect_error(ValueError, None):
        token_expand_clean(x, big, sigma, None, field[..., :24, :42])
    out32, _ = token_expand_clean(x.float(), big, sigma, None, field)
    assert out32.dtype == torch.float32 and float((out32.double() - plain).abs().max()) < 1e-5


def test_token_band_catchup_puts_the_new_feature_coefficients_on_the_straight_path(expect_error):
    small, big, sigma, sigma_next = (24, 42), (48, 84), 0.8125, 0.7955
    lead = (1, 3, 2)
    field = _randn((*lead, *big), 79)
    x0_big = _randn((*lead, *big), 80)  # the picture the "model" aims at
    state_small, _ = _coupled_state(lead, small, field, sigma, 81)
    before, aligned = token_expand_clean(state_small, big, sigma, None, field)
    noise_big = idct2(field)
    after = before + (sigma_next - aligned) * (noise_big - x0_big)  # one Euler step of a straight-path model
    caught = token_band_catchup(before, after, small, aligned, sigma_next, field)
    unit = dct2(token_features(noise_big))  # the same noise in the token features' DCT domain
    picture = dct2(token_features(x0_big))
    got = dct2(token_features(caught))
    new = torch.ones((4, 24, 42), dtype=torch.bool)
    new[:, :12, :21] = False
    assert (
        float((got[..., new] - (sigma_next * unit[..., new] + (1 - sigma_next) * picture[..., new])).abs().max())
        < 1e-10
    )
    euler = dct2(token_features(after))
    assert float((got[..., :12, :21] - euler[..., :12, :21]).abs().max()) < 1e-12  # the carried block: untouched
    assert float((got[..., new] - euler[..., new]).abs().max()) > 1e-2
    # band "all": the whole state = the aim with the known noise, as in the DCT version
    rebuilt = token_band_catchup(before, after, small, aligned, sigma_next, field, band="all")
    assert float((rebuilt - ((1 - sigma_next) * x0_big + sigma_next * noise_big)).abs().max()) < 1e-10
    assert (
        float((token_band_catchup(before, after, small, aligned, sigma_next, field, strength=0.0) - after).abs().max())
        < 1e-12
    )
    out32 = token_band_catchup(before.float(), after.float(), small, aligned, sigma_next, field)
    assert out32.dtype == torch.float32
    with expect_error(ValueError, None):
        token_band_catchup(before, after, small, aligned, sigma_next, field[..., :24, :42])


# ------------------------------------------------------------------- 7. Per-channel tables and the gains made from them


def test_dct_power_map_radial_spectrum_and_slopes(expect_error):
    noise = _randn((4, 3, 32, 24, 42), 90)
    power = dct_power_map(noise)
    assert power.shape == (3, 24, 42) and power.dtype == F64
    assert (
        float(power.mean()) == pytest.approx(1.0, rel=0.02) and float((power - 1).abs().max()) < 0.8
    )  # 128 samples each
    assert dct_power_map(noise[0], channel_dim=0).shape == (3, 24, 42)
    # one DCT basis function per channel: all of its power at that coefficient
    basis = torch.zeros((1, 2, 1, 24, 42), dtype=F64)
    basis[0, 0, 0, 5, 7] = 3.0
    basis[0, 1, 0, 23, 0] = 2.0
    single = dct_power_map(idct2(basis))
    assert single[0, 5, 7] == pytest.approx(9.0, rel=1e-12) and single[1, 23, 0] == pytest.approx(4.0, rel=1e-12)
    assert float(single.sum()) == pytest.approx(13.0, rel=1e-12)
    # radial version: rings of the rounded radial frequency, DC left out
    freqs, radial = dct_radial_spectrum(power)
    bins = torch.floor(dct_radial_frequency(24, 42) + 0.5).to(torch.int64)
    assert freqs.tolist() == [float(v) for v in range(1, int(bins.max()) + 1)] and int(bins.max()) == 16
    assert radial.shape == (3, 16)
    for w in (1, 7, 12, 16):
        assert float((radial[:, w - 1] - power[:, bins == w].mean(dim=1)).abs().max()) < 1e-13
    # slopes: a power law that is constant per ring comes back exactly
    slopes = torch.tensor([0.33, 1.0, 2.0, 3.3], dtype=F64)
    full_bins = torch.floor(dct_radial_frequency(48, 84) + 0.5).clamp(min=0.5)
    maps = 7.0 * full_bins.unsqueeze(0) ** (-slopes.reshape(4, 1, 1))
    fitted, r2 = fit_channel_slopes(maps)
    assert float((fitted - slopes).abs().max()) < 1e-9 and float((r2 - 1).abs().max()) < 1e-9
    assert float((fit_channel_slopes(maps, 4.0, 20.0)[0] - slopes).abs().max()) < 1e-9
    with expect_error(ValueError, None):
        fit_channel_slopes(maps[0])
    with expect_error(ValueError, None):
        dct_power_map(noise, channel_dim=-1)


def test_token_power_map():
    noise = _randn((4, 3, 32, 24, 42), 91)
    power = token_power_map(noise)
    assert power.shape == (3, 4, 12, 21)
    assert (
        float(power.mean()) == pytest.approx(1.0, rel=0.02) and float((power - 1).abs().max()) < 0.8
    )  # 128 samples each
    rows = torch.arange(24, dtype=F64).reshape(24, 1)
    row_parity = ((1 - 2 * (rows % 2)).expand(24, 42) * 0.5).reshape(1, 1, 1, 24, 42)
    single = token_power_map(row_parity)
    # a row-to-row alternation: the DC coefficient of the "row" feature and nothing else
    assert single[0, 2, 0, 0] == pytest.approx(0.25 * 24 * 42, rel=1e-12)
    assert float(single.sum()) == pytest.approx(0.25 * 24 * 42, rel=1e-12)
    # on the DCT plane the same pattern is column 0 only, 81 % of it on the last row
    plane = dct_power_map(row_parity)[0]
    assert float(plane[:, 1:].sum()) < 1e-20 and float(plane[23, 0] / plane.sum()) == pytest.approx(
        8 / math.pi**2, abs=2e-3
    )


def test_frequency_ramp_and_plane_smoothing(expect_error):
    w = torch.tensor([0.0, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 9.0], dtype=F64)
    ramp = frequency_ramp(w, 2.0, 4.0)
    assert ramp.tolist()[:3] == [0.0, 0.0, 0.0] and ramp.tolist()[-2:] == [1.0, 1.0]
    assert float(ramp[4]) == pytest.approx(0.5, abs=1e-15) and bool((ramp[1:] >= ramp[:-1]).all())
    assert float(ramp[3] + ramp[5]) == pytest.approx(1.0, abs=1e-15)  # a half cosine: symmetric about the middle
    with expect_error(ValueError, None):
        frequency_ramp(w, 4.0, 2.0)
    values = _randn((3, 24, 42), 92)
    assert torch.equal(smooth_dct_plane(values, 0), values)
    assert float((smooth_dct_plane(torch.full((24, 42), 2.5, dtype=F64), 3, (1, 1)) - 2.5).abs().max()) < 1e-14
    smoothed = smooth_dct_plane(values, 2, (1, 1))
    assert float(smoothed[:, 1:23, 1:41].var()) < 0.2 * float(values[:, 1:23, 1:41].var())
    for index in ((0, 0), (23, 0), (0, 41), (23, 41)):  # DC and the crossings of two special lines: unchanged
        assert torch.equal(smoothed[:, index[0], index[1]], values[:, index[0], index[1]])
    # the special lines do not mix with the inside: column 0, row 0, the last row and the last column
    for line in (lambda a: a[:, 0], lambda a: a[0, :], lambda a: a[23, :], lambda a: a[:, 41]):
        marked = torch.zeros((24, 42), dtype=F64)
        line(marked)[:] = 1.0
        out = smooth_dct_plane(marked, 2, (1, 1))
        assert torch.equal(out, marked)
    # without protected top lines the last row is part of the inside
    marked = torch.zeros((24, 42), dtype=F64)
    marked[23, :] = 1.0
    assert float(smooth_dct_plane(marked, 2, (0, 0))[22, 5]) > 0.1
    # an impulse inside spreads inside only, and its sum is kept away from the edges
    impulse = torch.zeros((24, 42), dtype=F64)
    impulse[10, 20] = 1.0
    out = smooth_dct_plane(impulse, 2, (1, 1))
    assert float(out.sum()) == pytest.approx(1.0, rel=1e-12) and float(out[10, 20]) == pytest.approx(
        (6 / 16) ** 2, rel=1e-12
    )
    assert float(out[0].abs().max()) == 0.0 and float(out[:, 0].abs().max()) == 0.0


def _per_cell_power_law(grid, slopes, level=1.0):
    """A native power map under the per-cell law: P_c(ky, kx) = level * (cycles per latent cell)^(-b_c), the
    same function of the frequency per cell on every grid (4:7 grids, so one number per coefficient)."""
    per_cell = dct_radial_frequency(*grid) / grid[0]  # cycles per short side / cells per short side
    per_cell = per_cell.clamp(min=0.25 / grid[0])
    return level * per_cell.unsqueeze(0) ** (-torch.as_tensor(slopes, dtype=F64).reshape(-1, 1, 1))


def test_channel_match_gain_is_the_power_ratio_at_the_same_coefficient(expect_error):
    small, big = (24, 42), (48, 84)
    source = 0.1 + torch.rand((3, *small), generator=_gen(93), dtype=F64)
    target = 0.1 + torch.rand((3, *big), generator=_gen(94), dtype=F64)
    raw = channel_match_gain(source, target, smooth=0, clip=None)
    want = torch.sqrt(target[:, :24, :42] / (4.0 * source))
    want[:, 0, 0] = 1.0
    assert raw.shape == (3, 24, 42) and float((raw - want).abs().max()) < 1e-13
    clipped = channel_match_gain(source, target, smooth=0)
    assert float((clipped - want.clamp(0.25, 2.0)).abs().max()) < 1e-13 and float(clipped[:, 0, 0].min()) == 1.0
    # a constant ratio survives the smoothing: target = r^2 * g_c^2 * source at every coefficient
    g = torch.tensor([0.6, 1.0, 1.5], dtype=F64).reshape(3, 1, 1)
    exact = torch.ones((3, *big), dtype=F64)
    exact[:, :24, :42] = 4.0 * g * g * source
    gain = channel_match_gain(source, exact)
    assert float((gain[:, 1:, 1:] - g).abs().max()) < 1e-13 and float((gain[:, 0, 0] - 1).abs().max()) == 0.0
    # the ramp: 1 up to w = 2, the full gain from w = 4 on, in between exp(ramp * log g)
    ramped = channel_match_gain(source, exact, ramp=(2.0, 4.0))
    w = dct_radial_frequency(*small)
    assert float((ramped[:, w <= 2.0] - 1).abs().max()) < 1e-13
    assert float((ramped[:, w >= 4.0] - g.reshape(3, 1)).abs().max()) < 1e-13
    middle = (w > 2.0) & (w < 4.0)
    assert float((ramped[:, middle] - g.reshape(3, 1) ** frequency_ramp(w[middle], 2.0, 4.0)).abs().max()) < 1e-13
    # non-integer growth: the area ratio comes from the two maps
    mid = torch.ones((3, 32, 56), dtype=F64)
    mid[:, :24, :42] = (16.0 / 9.0) * g * g * source
    assert float((channel_match_gain(source, mid)[:, 1:, 1:] - g).abs().max()) < 1e-13
    with expect_error(ValueError, None):
        channel_match_gain(target, source)
    with expect_error(ValueError, None):
        channel_match_gain(source, target[:2])
    with expect_error(ValueError, None):
        channel_match_gain(source - 1.0, target)


def test_slope_law_is_the_power_match_of_a_self_similar_channel(expect_error):
    """Per-cell law with a power-law spectrum: the measured power match IS r^(b_c / 2 - 1) at every coefficient."""
    slopes = torch.tensor([0.33, 1.0, 2.0, 3.3], dtype=F64)
    for small, big in (((24, 42), (48, 84)), ((24, 42), (32, 56)), ((32, 56), (40, 70)), ((40, 70), (48, 84))):
        r = big[0] / small[0]
        source, target = _per_cell_power_law(small, slopes), _per_cell_power_law(big, slopes)
        match = channel_match_gain(source, target, smooth=0, clip=None)
        law = channel_slope_gain(*small, r, slopes, ramp=None, clip=None)
        want = r ** (0.5 * slopes - 1.0)
        assert float((law - want.reshape(4, 1, 1)).abs().max()) < 1e-13
        inside = torch.ones(small, dtype=torch.bool)
        inside[0, 0] = False
        inside[0, 1] = False  # below the clamp of the test's law
        assert float((match[:, inside] - law[:, inside]).abs().max()) < 1e-12
        radial = channel_match_gain_radial(source, target, clip=None)
        w = dct_radial_frequency(*small)
        assert float((radial[:, w >= 1.0] / want.reshape(4, 1) - 1).abs().max()) < 0.05  # rings average the law
    # SPEED's premise is the channel with slope 2: gain 1; flat channels are turned down, steep ones up
    law = channel_slope_gain(24, 42, 2.0, slopes)
    w = dct_radial_frequency(24, 42)
    assert float((law[2] - 1).abs().max()) < 1e-15
    assert float((law[:, w <= 2.0] - 1).abs().max()) < 1e-15  # the ramp: nothing below w = 2
    assert float((law[0][w >= 4.0] - 2.0 ** (0.33 / 2 - 1)).abs().max()) < 1e-15 and 2.0 ** (
        0.33 / 2 - 1
    ) == pytest.approx(0.5606, abs=1e-4)
    assert float((law[3][w >= 4.0] - 2.0 ** (3.3 / 2 - 1)).abs().max()) < 1e-15
    assert bool((law[0] <= 1).all()) and bool((law[3] >= 1).all())
    assert (
        float(channel_slope_gain(24, 42, 2.0, [8.0]).max()) == 2.0
        and float(channel_slope_gain(24, 42, 2.0, [-4.0]).min()) == 0.25
    )
    # the chain 24 -> 32 -> 40 -> 48 multiplies to the direct step (above the ramp)
    chain = (
        channel_slope_gain(24, 42, 32 / 24, slopes)[:, 20, 5] * channel_slope_gain(32, 56, 40 / 32, slopes)[:, 20, 5]
    )
    chain = chain * channel_slope_gain(40, 70, 48 / 40, slopes)[:, 20, 5]
    assert float((chain - channel_slope_gain(24, 42, 2.0, slopes)[:, 20, 5]).abs().max()) < 1e-13
    with expect_error(ValueError, None):
        channel_slope_gain(24, 42, 0.0, slopes)


def test_channel_match_gain_radial_reads_the_same_frequency_per_frame():
    small, big = (24, 42), (48, 84)
    bins_small = torch.floor(dct_radial_frequency(*small) + 0.5).to(torch.int64)
    bins_big = torch.floor(dct_radial_frequency(*big) + 0.5).to(torch.int64)
    level = torch.tensor([3.0, 0.5], dtype=F64).reshape(2, 1, 1)
    ring_gain = torch.linspace(0.5, 1.6, 17, dtype=F64)  # wanted gain per ring 0..16
    source = level / (1.0 + bins_small.to(F64))  # constant per ring
    target = 4.0 * (ring_gain[bins_big.clamp(max=16)] ** 2) * level / (1.0 + bins_big.to(F64))
    gain = channel_match_gain_radial(source, target, clip=None)
    assert gain.shape == (2, 24, 42)
    for k in (2, 4, 10, 20, 22):  # column 0, even rows: w = k / 2 is an integer, no interpolation
        assert float((gain[:, k, 0] - ring_gain[k // 2]).abs().max()) < 1e-12
    assert float((gain[:, 5, 0] - torch.sqrt(ring_gain[2] * ring_gain[3])).abs().max()) < 1e-12  # w = 2.5: log-linear
    assert float(gain[:, 0, 0].max()) == 1.0
    ramped = channel_match_gain_radial(source, target, ramp=(2.0, 4.0))
    assert (
        float((ramped[:, 2, 0] - 1).abs().max()) < 1e-13
        and float((ramped[:, 10, 0] - ring_gain[5]).abs().max()) < 1e-12
    )


def test_top_move_gain_gives_the_moved_lines_the_power_of_the_target_grid(expect_error):
    small, big = (24, 42), (48, 84)
    source = 0.1 + torch.rand((3, *small), generator=_gen(95), dtype=F64)
    target = 0.1 + torch.rand((3, *big), generator=_gen(96), dtype=F64)
    move = top_move_gain(source, target, 1, 1, smooth=0, clip=None)
    assert (move.rows, move.cols) == (1, 1)
    assert (
        move.row_gain.shape == (3, 1, 41) and move.col_gain.shape == (3, 23, 1) and move.corner_gain.shape == (3, 1, 1)
    )
    assert (
        float((move.row_gain[:, 0] - torch.sqrt(target[:, 47, :41] / (4.0 * source[:, 23, :41]))).abs().max()) < 1e-13
    )
    assert (
        float((move.col_gain[:, :, 0] - torch.sqrt(target[:, :23, 83] / (4.0 * source[:, :23, 41]))).abs().max())
        < 1e-13
    )
    assert (
        float((move.corner_gain[:, 0, 0] - torch.sqrt(target[:, 47, 83] / (4.0 * source[:, 23, 41]))).abs().max())
        < 1e-13
    )
    smooth = top_move_gain(source, target, 1, 1)
    assert torch.equal(
        smooth.row_gain[:, 0, 0], move.row_gain[:, 0, 0].clamp(0.25, 2.0)
    )  # the stripe coefficient: as measured
    assert float(smooth.row_gain.min()) >= 0.25 and float(smooth.row_gain.max()) <= 2.0
    assert float(torch.log(smooth.row_gain[:, 0, 1:]).var()) < float(
        torch.log(move.row_gain[:, 0, 1:].clamp(0.25, 2.0)).var()
    )
    two = top_move_gain(source, target, 2, 0, smooth=0, clip=None)
    assert two.row_gain.shape == (3, 2, 42) and two.col_gain is None and two.corner_gain is None
    assert float((two.row_gain - torch.sqrt(target[:, 46:, :42] / (4.0 * source[:, 22:, :]))).abs().max()) < 1e-13
    # the moved state has the target's power on its last row: gain^2 * r^2 * P_source = P_target
    assert float((move.row_gain[:, 0] ** 2 * 4.0 * source[:, 23, :41] - target[:, 47, :41]).abs().max()) < 1e-12
    with expect_error(ValueError, None):
        top_move_gain(source, target, 0, 0)


def test_token_match_gain(expect_error):
    source = 0.1 + torch.rand((3, 4, 12, 21), generator=_gen(97), dtype=F64)
    target = 0.1 + torch.rand((3, 4, 24, 42), generator=_gen(98), dtype=F64)
    raw = token_match_gain(source, target, smooth=0, clip=None)
    want = torch.sqrt(target[..., :12, :21] / (4.0 * source))
    want[:, 0, 0, 0] = 1.0  # the mean feature's DC only; the details' DC (token-locked patterns) is matched
    assert raw.shape == (3, 4, 12, 21) and float((raw - want).abs().max()) < 1e-13
    assert float((raw[:, 2, 0, 0] - torch.sqrt(target[:, 2, 0, 0] / (4.0 * source[:, 2, 0, 0]))).abs().max()) < 1e-13
    by_class = token_match_gain(source, target, per_class=True, clip=None)
    assert by_class.shape == (3, 4, 1, 1)
    assert (
        float(
            (
                by_class[..., 0, 0]
                - torch.sqrt(target[..., :12, :21].sum(dim=(-2, -1)) / (4.0 * source.sum(dim=(-2, -1))))
            )
            .abs()
            .max()
        )
        < 1e-13
    )
    details_only = token_match_gain(source, target, per_class=True, mean_gain=1.0)
    assert float((details_only[:, 0] - 1).abs().max()) == 0.0
    assert float((details_only[:, 1:] - by_class[:, 1:].clamp(0.25, 2.0)).abs().max()) < 1e-13
    ramped = token_match_gain(source, target, smooth=0, clip=None, ramp=(2.0, 4.0))
    w = dct_radial_frequency(12, 21)
    assert float((ramped[:, 0][:, w <= 2.0] - 1).abs().max()) < 1e-13  # the mean feature fades in
    assert float((ramped[:, 1:] - raw[:, 1:]).abs().max()) < 1e-13  # the details do not
    assert float((token_match_gain(source, target, mean_gain=0.5)[:, 0] - 0.5).abs().max()) == 0.0
    with expect_error(ValueError, None):
        token_match_gain(source[:, :3], target[:, :3])
