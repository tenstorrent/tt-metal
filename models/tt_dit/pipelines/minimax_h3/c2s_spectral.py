# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Spectral tools for Coarse-to-Sparse (C2S) on host latents: the resolution transition and the spectrum
measurement.

Host-side torch, float64 inside, no ttnn.

* :func:`spectral_expand` is SPEED's "spectral noise expansion" with timestep alignment (arXiv 2605.18736,
  Sec. 4.1, Eq. (5)-(6)), which C2S (arXiv 2612.10446) reuses unchanged: per (channel, frame) slice an
  orthonormal 2-D DCT, the low block copied as is, every new coefficient filled with ``sigma * N(0, 1)``,
  inverse DCT, times ``kappa``.
* :func:`spectral_resize` is the same transform without noise (crop or zero-pad), for analysis and for
  looking at a small-grid latent at full size.
* :func:`spatial_power_spectrum`, :func:`temporal_power_spectrum` and :func:`fit_power_law` measure the
  power law ``P(w) = A * w**(-beta)`` that the schedules in ``c2s_schedule`` need.

Conventions: ``sigma`` is the H3 scheduler's sigma (1 = noise; the papers' ``t``). All transforms are
orthonormal, so unit white noise has power 1 at every frequency. Spatial frequency is in cycles per SHORT
frame side, temporal frequency in cycles per clip (same units as ``c2s_schedule``).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple, Optional, Sequence, Tuple, Union

import torch

from .c2s_schedule import aligned_sigma, growth_ratio, kappa

_F64 = torch.float64


# --------------------------------------------------------------------------------------------------- Orthonormal DCT-II


@lru_cache(maxsize=64)
def _dct(n: int) -> torch.Tensor:
    i = torch.arange(n, dtype=_F64)
    k = i.unsqueeze(1)
    d = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n)) * math.sqrt(2.0 / n)
    d[0] = d[0] / math.sqrt(2.0)
    return d


def dct_matrix(n: int) -> torch.Tensor:
    """Orthonormal DCT-II matrix ``D`` (float64, ``n x n``): ``coefficients = D @ x`` and ``x = D.T @ coefficients``.

    ``D[k, i] = c_k * cos(pi * (2 i + 1) * k / (2 n))`` with ``c_0 = sqrt(1 / n)`` and ``c_k = sqrt(2 / n)``.
    Row ``k`` is ``k / 2`` cycles per side.
    """
    if n < 1:
        raise ValueError(f"size must be positive, got {n}")
    return _dct(int(n)).clone()


def dct2(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal 2-D DCT-II over the last two axes (each leading index is one slice). Returns float64."""
    x = x.to(_F64)
    return _dct(x.shape[-2]) @ x @ _dct(x.shape[-1]).transpose(0, 1)


def idct2(coefficients: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`dct2`. Returns float64."""
    c = coefficients.to(_F64)
    return _dct(c.shape[-2]).transpose(0, 1) @ c @ _dct(c.shape[-1])


# ------------------------------------------------------------------------------------------------ Resolution transition


def spectral_expand(
    x: torch.Tensor,
    new_hw: Tuple[int, int],
    sigma: float,
    generator: Optional[torch.Generator] = None,
    *,
    noise: Optional[torch.Tensor] = None,
    gain: Optional[torch.Tensor] = None,
    gain_generator: Optional[torch.Generator] = None,
    gain_noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Grow noisy latents ``(..., h, w)`` to ``(..., H2, W2)`` and return them with the aligned sigma.

    For H3 the input is ``(B, C, T, h, w)`` normalised latents at scheduled ``sigma``; the time axis is not
    touched. Per slice: 2-D orthonormal DCT, the ``h x w`` block copied unscaled into the low corner of an
    ``H2 x W2`` array whose other entries are ``sigma * N(0, 1)``, inverse DCT, times
    ``kappa = r / (1 + (r - 1) sigma)`` with ``r = sqrt(H2 * W2 / (h * w))``.

    The model then runs at the returned ``sigma~ = kappa * sigma`` (higher than ``sigma``). If the input is
    ``(1 - sigma) * x0_small + sigma * noise``, the output is exactly ``(1 - sigma~) * x0_big + sigma~ * noise``
    with unit white noise, where ``x0_big`` is the same picture on the large grid.

    generator  the new coefficients come from ONE call ``torch.randn(*x.shape[:-2], H2, W2, dtype=float64,
               generator=generator)`` (the low block of that draw is not used).
    noise      instead of a generator: that unit-normal array, given explicitly (coefficient domain).
    gain       equalised expansion (not in SPEED): an array over the carried low block, ``(h, w)`` or anything
               that broadcasts to ``(..., h, w)``, values in [0, 1]. A carried coefficient ``c`` becomes
               ``g * c + sigma * sqrt(1 - g^2) * n`` with fresh unit noise ``n``: the signal part is scaled by
               ``g`` and the noise part stays white at level ``sigma``. Everything else is as without it.
               ``None`` (the default) is SPEED's expansion, unchanged.
    gain_generator, gain_noise   where ``n`` comes from: ONE call ``torch.randn(*x.shape, dtype=float64,
               generator=gain_generator)``, or that array given explicitly. Only used with ``gain``.

    Returns ``(x_expanded in x's dtype, aligned sigma as float)``.
    """
    if x.ndim < 2:
        raise ValueError("x needs at least the two spatial axes")
    if not 0.0 <= sigma <= 1.0:
        raise ValueError(f"sigma must be in [0, 1], got {sigma}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    big_h, big_w = int(new_hw[0]), int(new_hw[1])
    if big_h < h or big_w < w or big_h * big_w == h * w:
        raise ValueError(f"cannot expand ({h}, {w}) to ({big_h}, {big_w}): no axis may shrink and one must grow")
    shape = (*x.shape[:-2], big_h, big_w)
    if noise is None:
        if generator is None:
            raise ValueError("give a torch.Generator (or the noise itself): the expansion must be reproducible")
        noise = torch.randn(shape, generator=generator, dtype=_F64)
    elif tuple(noise.shape) != shape:
        raise ValueError(f"noise must have shape {shape}, got {tuple(noise.shape)}")

    coefficients = float(sigma) * noise.to(_F64)
    low = dct2(x)
    if gain is not None:
        low = _apply_gain(low, gain, float(sigma), gain_generator, gain_noise)
    coefficients[..., :h, :w] = low
    r = growth_ratio(h * w, big_h * big_w)
    out = kappa(float(sigma), r) * idct2(coefficients)
    dtype = x.dtype if x.is_floating_point() else _F64
    return out.to(dtype), aligned_sigma(float(sigma), r)


def _apply_gain(
    low: torch.Tensor,
    gain: torch.Tensor,
    sigma: float,
    generator: Optional[torch.Generator],
    noise: Optional[torch.Tensor],
) -> torch.Tensor:
    """``g * low + sigma * sqrt(1 - g^2) * n`` on the carried DCT block (float64)."""
    g = torch.as_tensor(gain, dtype=_F64)
    if g.ndim < 2 or tuple(g.shape[-2:]) != tuple(low.shape[-2:]) or g.ndim > low.ndim:
        raise ValueError(f"gain must cover the carried block {tuple(low.shape[-2:])}, got {tuple(g.shape)}")
    if tuple(torch.broadcast_shapes(g.shape, low.shape)) != tuple(low.shape):
        raise ValueError(f"gain {tuple(g.shape)} does not broadcast to the carried block {tuple(low.shape)}")
    if not bool(torch.isfinite(g).all()) or float(g.min()) < 0.0 or float(g.max()) > 1.0:
        raise ValueError("gain values must lie in [0, 1]")
    if noise is None:
        if generator is None:
            raise ValueError("an expansion with gain needs gain_generator (or gain_noise): it must be reproducible")
        noise = torch.randn(tuple(low.shape), generator=generator, dtype=_F64)
    elif tuple(noise.shape) != tuple(low.shape):
        raise ValueError(f"gain_noise must have shape {tuple(low.shape)}, got {tuple(noise.shape)}")
    return g * low + sigma * torch.sqrt(1.0 - g * g) * noise.to(_F64)


def band_catchup(
    x_before: torch.Tensor,
    x_after: torch.Tensor,
    low_hw: Tuple[int, int],
    sigma_before: float,
    sigma_after: float,
    noise: torch.Tensor,
    strength: float = 1.0,
    band: str = "new",
    carried: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Put the coefficients that an expansion filled with noise back on the sampler's straight path after the
    first forward on the new grid (not in SPEED; for models that build every band from the first step on).

    ``carried`` (optional): a bool array over the new grid's DCT plane, ``(H2, W2)`` or broadcastable to the
    state, True where the expansion put carried content. It replaces the rectangle ``low_hw`` (which is then only
    checked for size) for hand-overs whose carried coefficients are not the low rectangle (a dropped top row, a
    top row moved to the new grid's top row: :func:`spectral_expand_clean`). ``None`` is the rectangle, as before.

    ``x_before`` is the state right after :func:`spectral_expand` (at ``sigma_before``, its aligned sigma),
    ``x_after`` the state one Euler step later (at ``sigma_after``), both ``(..., H2, W2)``; ``low_hw`` is the
    carried block ``(h, w)`` and ``noise`` the unit-noise coefficient array ``(..., H2, W2)`` the expansion took
    its new coefficients from, so a new coefficient was ``sigma_before * noise`` before the step.

    The velocity the model used is ``v = (x_after - x_before) / (sigma_after - sigma_before)``. For a new
    coefficient ``d = noise - v`` is the clean value the model aims at (its x0 prediction divided by
    ``sigma_before``); the Euler step leaves the coefficient at ``sigma_after * noise + (sigma_before -
    sigma_after) * d``, i.e. with only a small share of ``d``, while a coefficient that had been on the grid from
    the start would hold ``(1 - sigma_after) * d``. This function sets every new coefficient to

        ``sigma_after * noise + ((sigma_before - sigma_after) + strength * (1 - sigma_before)) * d``

    (``strength = 1``: fully on the path, ``0``: the Euler result unchanged) and leaves the carried block as the
    Euler step made it.

    ``band="all"`` does the same to the carried block too (its noise is ``noise`` as well: the unit noise the
    carried state holds): every coefficient becomes ``sigma_after * noise + (1 - sigma_after) * d`` at strength 1,
    i.e. the state is rebuilt from the picture the new grid's first forward aims at and the known noise, and
    what the smaller grid had put into the carried coefficients is dropped. In general the result is
    ``euler + strength * (rebuilt - euler)`` on the chosen coefficients.

    ``band="all_x0"`` rebuilds the carried block from the forward's x0 prediction instead of ``d``:
    ``sigma_after * noise + (1 - sigma_after) * (x_before - sigma_before * v)``. The prediction is
    ``sigma_before * d + (1 - sigma_before) * carried picture``; ``d`` alone moves away from the carried picture
    by another ``(1 - sigma_before) / sigma_before`` of their difference, which adds up over several grid
    changes. The new coefficients get ``d`` as in the other modes. Returns ``x_after``'s dtype.
    """
    if x_before.shape != x_after.shape or tuple(noise.shape) != tuple(x_before.shape):
        raise ValueError(
            f"shapes differ: before {tuple(x_before.shape)}, after {tuple(x_after.shape)}, noise {tuple(noise.shape)}"
        )
    h, w = int(low_hw[0]), int(low_hw[1])
    if h > x_before.shape[-2] or w > x_before.shape[-1] or (h, w) == tuple(x_before.shape[-2:]):
        raise ValueError(f"the carried block {(h, w)} must be smaller than the grid {tuple(x_before.shape[-2:])}")
    if not 0.0 <= sigma_after < sigma_before <= 1.0:
        raise ValueError(f"need 0 <= sigma_after < sigma_before <= 1, got {sigma_after}, {sigma_before}")
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    if band not in ("new", "all", "all_x0"):
        raise ValueError(f"band must be 'new', 'all' or 'all_x0', got {band!r}")
    before, after = dct2(x_before), dct2(x_after)
    unit = noise.to(_F64)
    velocity = (after - before) / (float(sigma_after) - float(sigma_before))
    aim = unit - velocity
    rebuilt = float(sigma_after) * unit + (1.0 - float(sigma_after)) * aim
    dtype = x_after.dtype if x_after.is_floating_point() else _F64
    if carried is not None:
        mask = torch.as_tensor(carried)
        if mask.dtype != torch.bool:
            raise ValueError("carried must be a bool array over the new grid's DCT plane")
        try:
            mask = mask.broadcast_to(before.shape)
        except RuntimeError:
            raise ValueError(
                f"carried {tuple(mask.shape)} does not broadcast to the state {tuple(before.shape)}"
            ) from None
        if band == "all_x0":
            prediction = before - float(sigma_before) * velocity
            rebuilt = torch.where(mask, float(sigma_after) * unit + (1.0 - float(sigma_after)) * prediction, rebuilt)
        out = after + float(strength) * (rebuilt - after)
        if band == "new":
            out = torch.where(mask, after, out)
        return idct2(out).to(dtype)
    if band == "all_x0":
        prediction = before[..., :h, :w] - float(sigma_before) * velocity[..., :h, :w]
        rebuilt[..., :h, :w] = float(sigma_after) * unit[..., :h, :w] + (1.0 - float(sigma_after)) * prediction
    out = after + float(strength) * (rebuilt - after)
    if band == "new":
        out[..., :h, :w] = after[..., :h, :w]
    return idct2(out).to(dtype)


# ------------------------------------------------------------------------------ Gain tables for the equalised expansion

HANDOVER_GAINS = ("none", "equal", "taper", "equal+taper")


def dct_radial_frequency(height: int, width: int) -> torch.Tensor:
    """Radial frequency of every 2-D DCT coefficient of a ``height x width`` slice, float64 ``[height, width]``.

    In cycles per SHORT side, the unit of :func:`spatial_power_spectrum`: DCT index ``k`` along an axis of
    ``n`` samples is ``k / 2`` cycles per that side, so for a landscape grid
    ``w(ky, kx) = sqrt((ky / 2)^2 + (kx / 2 * height / width)^2)``. The Nyquist limit of the grid is
    ``min(height, width) / 2``; the corners of the block lie beyond it.
    """
    if height < 1 or width < 1:
        raise ValueError(f"grid sizes must be positive, got {height}x{width}")
    short = min(height, width)
    ky = torch.arange(height, dtype=_F64) * (0.5 * short / height)
    kx = torch.arange(width, dtype=_F64) * (0.5 * short / width)
    return torch.sqrt(ky.unsqueeze(1) ** 2 + kx.unsqueeze(0) ** 2)


def taper_gain(height: int, width: int, rho: float) -> torch.Tensor:
    """Cosine roll-off over the DCT block of a ``height x width`` grid, float64 ``[height, width]``.

    1 up to ``rho`` times the grid's Nyquist limit, ``cos^2`` down to 0 at the Nyquist limit, 0 beyond it (the
    corners of the block). ``rho = 1`` is a hard radial cut at the Nyquist limit.
    """
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    frequency = dct_radial_frequency(height, width)
    nyquist = min(height, width) / 2.0
    start = rho * nyquist
    if nyquist - start <= 0.0:
        return (frequency <= nyquist).to(_F64)
    position = ((frequency - start) / (nyquist - start)).clamp(0.0, 1.0)
    return torch.cos(0.5 * math.pi * position) ** 2


def equal_gain(
    height: int,
    width: int,
    source_power: Union[torch.Tensor, Sequence[float]],
    target_power: Union[torch.Tensor, Sequence[float]],
    area_ratio: float,
) -> torch.Tensor:
    """Gain that brings a native ``height x width`` sample to the spectrum the larger grid expects.

    ``source_power`` and ``target_power`` are the native radial spectra of the source and the target grid as
    :func:`spatial_power_spectrum` returns them (bin ``i`` is frequency ``i + 1`` cycles per short side, each
    in its own orthonormal units). SPEED's premise is ``P_target(w) = area_ratio * P_source(w)``; where a
    native source sample has more than that, the carried coefficient is scaled down:

        ``g(w) = min(1, sqrt(P_target(w) / (area_ratio * P_source(w))))``

    The ratio is interpolated linearly in ``w`` (in log space) between the integer bins, held at the first
    bin below frequency 1 and at the last source bin above it; the DC coefficient always gets 1.
    Returns float64 ``[height, width]``.
    """
    source = torch.as_tensor(source_power, dtype=_F64).flatten()
    target = torch.as_tensor(target_power, dtype=_F64).flatten()
    bins = int(source.numel())
    if bins < 1 or int(target.numel()) < bins:
        raise ValueError(f"the target spectrum ({int(target.numel())} bins) must cover the source's {bins} bins")
    if area_ratio <= 0.0:
        raise ValueError(f"area_ratio must be positive, got {area_ratio}")
    if not bool((source > 0).all()) or not bool((target[:bins] > 0).all()):
        raise ValueError("spectra must be positive")
    log_ratio = torch.log(target[:bins] / (float(area_ratio) * source))  # at w = 1 .. bins
    position = (dct_radial_frequency(height, width) - 1.0).clamp(0.0, float(bins - 1))
    lower = position.floor().to(torch.int64).clamp(max=bins - 1)
    upper = (lower + 1).clamp(max=bins - 1)
    fraction = position - lower.to(_F64)
    interpolated = log_ratio[lower] * (1.0 - fraction) + log_ratio[upper] * fraction
    gain = torch.exp(0.5 * interpolated).clamp(max=1.0)
    gain[0, 0] = 1.0
    return gain


def handover_gain(
    kind: str,
    src_hw: Tuple[int, int],
    dst_hw: Tuple[int, int],
    *,
    rho: float = 0.75,
    source_power: Union[torch.Tensor, Sequence[float], None] = None,
    target_power: Union[torch.Tensor, Sequence[float], None] = None,
) -> Optional[torch.Tensor]:
    """The ``gain`` array of :func:`spectral_expand` for one grid change, or None for ``kind="none"``.

    ``equal`` = :func:`equal_gain` from the two native spectra (area ratio from the two grids), ``taper`` =
    :func:`taper_gain` with ``rho`` on the source grid, ``equal+taper`` = their product.
    """
    if kind not in HANDOVER_GAINS:
        raise ValueError(f"handover gain must be one of {HANDOVER_GAINS}, got {kind!r}")
    if kind == "none":
        return None
    height, width = int(src_hw[0]), int(src_hw[1])
    gain = torch.ones((height, width), dtype=_F64)
    if "equal" in kind:
        if source_power is None or target_power is None:
            raise ValueError("an 'equal' gain needs the native spectra of the source and the target grid")
        area_ratio = (int(dst_hw[0]) * int(dst_hw[1])) / (height * width)
        gain = equal_gain(height, width, source_power, target_power, area_ratio)
    if "taper" in kind:
        gain = gain * taper_gain(height, width, rho)
    return gain


# ----------------------- Clean-part hand-over: a gain on what the smaller grid drew, the noise untouched (not in SPEED)
# With Euler steps and a known noise field the state is exactly ``x = sigma * z + C``; a gain on ``C`` alone keeps
# the new state's noise white at exactly ``sigma~`` for any non-negative gain (``G = 1`` is SPEED's expansion).


class TopMove(NamedTuple):
    """What :func:`spectral_expand_clean` does with the last ``rows`` DCT rows and ``cols`` DCT columns of the
    carried block (the place of a pattern that is locked to the grid: row ``h - 1`` is a row-to-row alternation):
    they leave the low block (as with a gain of 0 there) and go to the LAST rows / columns of the new block, row
    ``h - 1 - j`` to row ``H2 - 1 - j`` at the same column and the same for columns, times these gains.

    row_gain     over ``(rows, w - cols)``, col_gain over ``(h - rows, cols)``, corner_gain over ``(rows, cols)``;
                 each may have a leading channel axis (see :func:`spectral_expand_clean`); ``None`` = 1.
    """

    rows: int
    cols: int
    row_gain: Optional[torch.Tensor] = None
    col_gain: Optional[torch.Tensor] = None
    corner_gain: Optional[torch.Tensor] = None


def _gain_array(value, lead: Tuple[int, ...], block: Tuple[int, ...], what: str) -> torch.Tensor:
    """``value`` as a float64 array that broadcasts to ``(*lead, *block)``. An array with ONE more axis than
    ``block`` is one gain per channel: for ``lead = (..., C, T)`` it gets the frame axis, ``(C, *block)`` ->
    ``(C, 1, *block)``. Values must be finite and not negative."""
    gain = torch.as_tensor(value, dtype=_F64)
    if gain.ndim == len(block) + 1 and len(lead) >= 2:
        gain = gain.unsqueeze(1)
    want = (*lead, *block)
    try:
        fits = tuple(torch.broadcast_shapes(tuple(gain.shape), want)) == want
    except RuntimeError:
        fits = False
    if not fits:
        raise ValueError(
            f"{what} {tuple(torch.as_tensor(value).shape)} does not fit the block {block} of a state {want}"
        )
    if not bool(torch.isfinite(gain).all()) or float(gain.min()) < 0.0:
        raise ValueError(f"{what} values must be finite and not negative")
    return gain


def _expansion_sizes(x: torch.Tensor, new_hw: Tuple[int, int], sigma: float) -> Tuple[int, int, int, int]:
    if x.ndim < 2:
        raise ValueError("x needs at least the two spatial axes")
    if not 0.0 <= sigma <= 1.0:
        raise ValueError(f"sigma must be in [0, 1], got {sigma}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    big_h, big_w = int(new_hw[0]), int(new_hw[1])
    if big_h < h or big_w < w or big_h * big_w == h * w:
        raise ValueError(f"cannot expand ({h}, {w}) to ({big_h}, {big_w}): no axis may shrink and one must grow")
    return h, w, big_h, big_w


def spectral_expand_clean(
    x: torch.Tensor,
    new_hw: Tuple[int, int],
    sigma: float,
    z_old: Optional[torch.Tensor],
    z_new_block: torch.Tensor,
    gain: Optional[torch.Tensor] = None,
    *,
    move: Optional[TopMove] = None,
) -> Tuple[torch.Tensor, float]:
    """Grow a state ``x = sigma * z_old + C`` on ``(..., h, w)`` to ``(..., H2, W2)`` with a gain on the clean
    part ``C`` only, and return it with the aligned sigma:

        ``x_new = sigma~ * idct2(z_new_block) + kappa * idct2(pad(gain * dct2(x - sigma * z_old)))``

    with ``r = sqrt(H2 * W2 / (h * w))``, ``kappa = r / (1 + (r - 1) sigma)``, ``sigma~ = kappa * sigma``
    (:func:`spectral_expand`'s). ``pad`` puts the ``h x w`` block into the low corner of an ``H2 x W2`` array of
    zeros.

    z_old        the unit noise of the old state, ``x``'s shape (spatial domain). ``None`` = the inverse DCT of
                 the low ``h x w`` block of ``z_new_block`` (the pipeline's coupled noise: every grid's noise is
                 the low block of one field); the block is then subtracted in the coefficient domain.
    z_new_block  the unit noise of the new state in the DCT domain, ``(..., H2, W2)``.
    gain         over the carried block: ``(h, w)``, ``(C, h, w)`` for a state ``(..., C, T, h, w)`` (one gain
                 per channel, every frame), or anything that broadcasts to ``(..., h, w)``. Any value >= 0.
                 ``None`` = 1. With ``z_old=None`` and no ``move`` that case runs SPEED's arithmetic itself and
                 is bit-identical to ``spectral_expand(x, new_hw, sigma, noise=z_new_block)``; a gain of ones
                 equals it to float64 rounding.
    move         :class:`TopMove`: the last rows / columns of the block are moved to the last rows / columns of
                 the new block instead of staying in place.

    Returns ``(x_new in x's dtype, aligned sigma as float)``.
    """
    sigma = float(sigma)
    h, w, big_h, big_w = _expansion_sizes(x, new_hw, sigma)
    lead = tuple(int(v) for v in x.shape[:-2])
    shape = (*lead, big_h, big_w)
    if tuple(z_new_block.shape) != shape:
        raise ValueError(f"z_new_block must have shape {shape}, got {tuple(z_new_block.shape)}")
    if z_old is not None and tuple(z_old.shape) != tuple(x.shape):
        raise ValueError(f"z_old must have x's shape {tuple(x.shape)}, got {tuple(z_old.shape)}")
    r = growth_ratio(h * w, big_h * big_w)
    dtype = x.dtype if x.is_floating_point() else _F64
    coefficients = sigma * z_new_block.to(_F64)
    if gain is None and move is None and z_old is None:
        coefficients[..., :h, :w] = dct2(x)  # sigma * z + C, as it is: SPEED's own arithmetic
        return (kappa(sigma, r) * idct2(coefficients)).to(dtype), aligned_sigma(sigma, r)
    if z_old is None:
        clean = dct2(x) - coefficients[..., :h, :w]
    else:
        clean = dct2(x.to(_F64) - sigma * z_old.to(_F64))
    carried = clean if gain is None else _gain_array(gain, lead, (h, w), "gain") * clean
    rows = cols = 0
    if move is not None:
        rows, cols = int(move.rows), int(move.cols)
        if not (0 <= rows < h and 0 <= cols < w) or rows + cols == 0:
            raise ValueError(
                f"move needs 0 <= rows < {h}, 0 <= cols < {w} and at least one of them, got {rows}, {cols}"
            )
        if (rows and big_h - rows < h) or (cols and big_w - cols < w):
            raise ValueError(
                f"move: the last {rows} rows / {cols} columns of ({big_h}, {big_w}) overlap the carried block ({h}, {w})"
            )
        carried = carried.clone() if carried is clean else carried
        if rows:
            carried[..., h - rows :, :] = 0.0
        if cols:
            carried[..., :, w - cols :] = 0.0
    coefficients[..., :h, :w] += carried
    if move is not None:

        def moved(
            part: Optional[torch.Tensor], block: Tuple[int, int], source: torch.Tensor, what: str
        ) -> torch.Tensor:
            return source if part is None else _gain_array(part, lead, block, what) * source

        if rows:
            coefficients[..., big_h - rows :, : w - cols] += moved(
                move.row_gain, (rows, w - cols), clean[..., h - rows :, : w - cols], "move.row_gain"
            )
        if cols:
            coefficients[..., : h - rows, big_w - cols :] += moved(
                move.col_gain, (h - rows, cols), clean[..., : h - rows, w - cols :], "move.col_gain"
            )
        if rows and cols:
            coefficients[..., big_h - rows :, big_w - cols :] += moved(
                move.corner_gain, (rows, cols), clean[..., h - rows :, w - cols :], "move.corner_gain"
            )
    return (kappa(sigma, r) * idct2(coefficients)).to(dtype), aligned_sigma(sigma, r)


# Token lattice: H3 patches the latents 2 x 2, so a token is four latent cells (a b / c d) of every channel; an
# orthonormal Haar transform inside each token gives four features per channel on the token grid:
TOKEN_FEATURES = ("mean", "col", "row", "diag")
# mean = (a + b + c + d) / 2, col = (a - b + c - d) / 2 (left minus right), row = (a + b - c - d) / 2 (top minus
# bottom), diag = (a - b - c + d) / 2.


def token_features(x: torch.Tensor) -> torch.Tensor:
    """``(..., h, w)`` latents (both even) as Haar features of their 2 x 2 tokens, float64 ``(..., 4, h / 2,
    w / 2)`` in the order :data:`TOKEN_FEATURES`. Orthonormal: sums of squares are kept, unit white noise stays
    unit white noise."""
    if x.ndim < 2 or x.shape[-2] % 2 or x.shape[-1] % 2:
        raise ValueError(f"token features need even spatial sizes, got {tuple(x.shape[-2:])}")
    x = x.to(_F64)
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.stack(((a + b + c + d), (a - b + c - d), (a + b - c - d), (a - b - c + d)), dim=-3) * 0.5


def token_features_inverse(features: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`token_features`: ``(..., 4, h_tok, w_tok)`` -> float64 ``(..., 2 h_tok, 2 w_tok)``."""
    if features.ndim < 3 or features.shape[-3] != 4:
        raise ValueError(f"features must be (..., 4, h_tok, w_tok), got {tuple(features.shape)}")
    f = features.to(_F64)
    mean, col, row, diag = f[..., 0, :, :], f[..., 1, :, :], f[..., 2, :, :], f[..., 3, :, :]
    out = torch.empty((*f.shape[:-3], 2 * f.shape[-2], 2 * f.shape[-1]), dtype=_F64)
    out[..., 0::2, 0::2] = (mean + col + row + diag) * 0.5
    out[..., 0::2, 1::2] = (mean - col + row - diag) * 0.5
    out[..., 1::2, 0::2] = (mean + col - row - diag) * 0.5
    out[..., 1::2, 1::2] = (mean - col - row + diag) * 0.5
    return out


def _token_sizes(h: int, w: int, big_h: int, big_w: int) -> None:
    if h % 2 or w % 2 or big_h % 2 or big_w % 2:
        raise ValueError(f"the token lattice needs even grids, got ({h}, {w}) -> ({big_h}, {big_w})")


def token_lift(clean: torch.Tensor, new_hw: Tuple[int, int], gain: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Noise-free lift of ``(..., h, w)`` to ``(..., H2, W2)`` on the token lattice, float64: Haar features of
    the 2 x 2 tokens, per feature an orthonormal 2-D DCT on the token grid whose block (times ``gain``) goes into
    the low corner of the larger token grid's DCT, inverse DCT, inverse Haar. No factor is applied: like the
    coefficient padding of :func:`spectral_expand` it is an isometry (for ``gain`` 1), a constant ``c`` becomes
    ``c / r``, and so does a pattern that is the same in every token (a row-to-row alternation stays one).

    gain  over ``(4, h_tok, w_tok)`` (feature, token DCT row, token DCT column): that shape, ``(C, 4, h_tok,
          w_tok)`` or ``(C, 4, 1, 1)`` for a state ``(..., C, T, h, w)``, or anything that broadcasts to the
          feature array ``(..., 4, h_tok, w_tok)``. Any value >= 0; ``None`` = 1.
    """
    h, w = int(clean.shape[-2]), int(clean.shape[-1])
    big_h, big_w = int(new_hw[0]), int(new_hw[1])
    _token_sizes(h, w, big_h, big_w)
    if big_h < h or big_w < w:
        raise ValueError(f"cannot lift ({h}, {w}) to ({big_h}, {big_w}): no axis may shrink")
    block = dct2(token_features(clean))
    if gain is not None:
        block = _gain_array(gain, tuple(int(v) for v in clean.shape[:-2]), (4, h // 2, w // 2), "gain") * block
    big = torch.zeros((*clean.shape[:-2], 4, big_h // 2, big_w // 2), dtype=_F64)
    big[..., : h // 2, : w // 2] = block
    return token_features_inverse(idct2(big))


def token_expand_clean(
    x: torch.Tensor,
    new_hw: Tuple[int, int],
    sigma: float,
    z_old: Optional[torch.Tensor],
    z_new_block: torch.Tensor,
    gain: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """:func:`spectral_expand_clean` with the clean part lifted on the token lattice (:func:`token_lift`):

        ``x_new = sigma~ * idct2(z_new_block) + kappa * token_lift(x - sigma * z_old, gain)``

    The noise is the same as there (the new grid's noise from the field in the latent DCT domain, white at
    ``sigma~``); only the picture is carried differently: what is locked to the small grid's token lattice lands
    on the large grid's token lattice instead of in the middle of its band, and the band the lift leaves empty
    is the middle one. ``z_old``, ``z_new_block`` and the return value as in :func:`spectral_expand_clean`;
    ``gain`` as in :func:`token_lift`. All four sizes must be even.
    """
    sigma = float(sigma)
    h, w, big_h, big_w = _expansion_sizes(x, new_hw, sigma)
    _token_sizes(h, w, big_h, big_w)
    shape = (*x.shape[:-2], big_h, big_w)
    if tuple(z_new_block.shape) != shape:
        raise ValueError(f"z_new_block must have shape {shape}, got {tuple(z_new_block.shape)}")
    if z_old is not None and tuple(z_old.shape) != tuple(x.shape):
        raise ValueError(f"z_old must have x's shape {tuple(x.shape)}, got {tuple(z_old.shape)}")
    block = z_new_block.to(_F64)
    old_noise = idct2(block[..., :h, :w]) if z_old is None else z_old.to(_F64)
    r = growth_ratio(h * w, big_h * big_w)
    aligned = aligned_sigma(sigma, r)
    out = aligned * idct2(block) + kappa(sigma, r) * token_lift(x.to(_F64) - sigma * old_noise, (big_h, big_w), gain)
    return out.to(x.dtype if x.is_floating_point() else _F64), aligned


def token_expand(
    x: torch.Tensor,
    new_hw: Tuple[int, int],
    sigma: float,
    generator: Optional[torch.Generator] = None,
    *,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """SPEED's expansion carried out on the token lattice (no gain, fresh noise): the token features' DCT block
    is copied into the low corner, every new coefficient of every feature is ``sigma * N(0, 1)``, inverse DCT,
    inverse Haar, times ``kappa``. Every step is orthonormal, so pure noise ``sigma * n`` comes out as pure white
    noise at the aligned sigma. ``noise`` (or ONE ``torch.randn`` call from ``generator``) has the shape of the
    new feature array, ``(..., 4, H2 / 2, W2 / 2)``. Returns ``(x_new in x's dtype, aligned sigma)``."""
    sigma = float(sigma)
    h, w, big_h, big_w = _expansion_sizes(x, new_hw, sigma)
    _token_sizes(h, w, big_h, big_w)
    shape = (*x.shape[:-2], 4, big_h // 2, big_w // 2)
    if noise is None:
        if generator is None:
            raise ValueError("give a torch.Generator (or the noise itself): the expansion must be reproducible")
        noise = torch.randn(shape, generator=generator, dtype=_F64)
    elif tuple(noise.shape) != shape:
        raise ValueError(f"noise must have shape {shape}, got {tuple(noise.shape)}")
    coefficients = sigma * noise.to(_F64)
    coefficients[..., : h // 2, : w // 2] = dct2(token_features(x))
    r = growth_ratio(h * w, big_h * big_w)
    out = kappa(sigma, r) * token_features_inverse(idct2(coefficients))
    return out.to(x.dtype if x.is_floating_point() else _F64), aligned_sigma(sigma, r)


def token_band_catchup(
    x_before: torch.Tensor,
    x_after: torch.Tensor,
    low_hw: Tuple[int, int],
    sigma_before: float,
    sigma_after: float,
    noise: torch.Tensor,
    strength: float = 1.0,
    band: str = "new",
) -> torch.Tensor:
    """:func:`band_catchup` for a state that :func:`token_expand_clean` made: the same rule in the DCT domain of
    the token features, where that expansion left every coefficient outside the low ``(h / 2, w / 2)`` block of
    each feature as pure noise. ``low_hw`` is the carried LATENT grid ``(h, w)``, ``noise`` the unit noise of
    the new state in the latent DCT domain, ``(..., H2, W2)`` (``z_new_block``). Returns ``x_after``'s dtype."""
    if x_before.shape != x_after.shape or tuple(noise.shape) != tuple(x_before.shape):
        raise ValueError(
            f"shapes differ: before {tuple(x_before.shape)}, after {tuple(x_after.shape)}, noise {tuple(noise.shape)}"
        )
    h, w = int(low_hw[0]), int(low_hw[1])
    _token_sizes(h, w, int(x_before.shape[-2]), int(x_before.shape[-1]))
    unit = dct2(token_features(idct2(noise)))  # the same unit noise, seen in the token features' DCT domain
    out = band_catchup(
        token_features(x_before),
        token_features(x_after),
        (h // 2, w // 2),
        sigma_before,
        sigma_after,
        unit,
        strength,
        band,
    )
    return token_features_inverse(out).to(x_after.dtype if x_after.is_floating_point() else _F64)


# Gain tables of the clean-part hand-over, from measured native power maps (:func:`dct_power_map`,
# :func:`token_power_map`): per channel and DCT coefficient, mean over frames and clips, white noise = 1.

CHANNEL_GAIN_CLIP = (0.25, 2.0)


def frequency_ramp(frequency: torch.Tensor, start: float, end: float) -> torch.Tensor:
    """0 up to ``start``, 1 from ``end`` on, a half cosine in between (float64, ``frequency``'s shape)."""
    if not 0.0 <= start < end:
        raise ValueError(f"the ramp needs 0 <= start < end, got {start}, {end}")
    position = ((frequency.to(_F64) - start) / (end - start)).clamp(0.0, 1.0)
    return 0.5 - 0.5 * torch.cos(math.pi * position)


def _binomial(values: torch.Tensor, dim: int) -> torch.Tensor:
    """One pass of the (1, 2, 1) / 4 kernel along ``dim``, the end values repeated."""
    n = values.shape[dim]
    if n < 2:
        return values
    first, last = values.narrow(dim, 0, 1), values.narrow(dim, n - 1, 1)
    down = torch.cat((first, values.narrow(dim, 0, n - 1)), dim=dim)
    up = torch.cat((values.narrow(dim, 1, n - 1), last), dim=dim)
    return 0.25 * down + 0.5 * values + 0.25 * up


def smooth_dct_plane(values: torch.Tensor, passes: int = 2, top: Tuple[int, int] = (0, 0)) -> torch.Tensor:
    """Smooth an array over the DCT plane ``(..., h, w)`` (give logarithms) without mixing its special lines.

    ``passes`` passes of a (1, 2, 1) / 4 kernel: along both axes inside the plane, and only along their own
    direction on row 0 (vertical patterns only), column 0 (horizontal stripes only) and the last ``top[0]`` rows
    and ``top[1]`` columns (the grid-locked lines). The DC value and the crossings of two special lines are not
    changed. ``passes = 0`` returns a copy."""
    if passes < 0 or min(top) < 0:
        raise ValueError(f"passes and top must not be negative, got {passes}, {top}")
    h, w = int(values.shape[-2]), int(values.shape[-1])
    tr, tc = int(top[0]), int(top[1])
    out = values.to(_F64).clone()
    if h - tr < 2 or w - tc < 2:
        return out
    for _ in range(int(passes)):
        inner = out[..., 1 : h - tr, 1 : w - tc]
        if inner.numel():
            out[..., 1 : h - tr, 1 : w - tc] = _binomial(_binomial(inner, -2), -1)
        out[..., 0, 1 : w - tc] = _binomial(out[..., 0, 1 : w - tc], -1)
        out[..., 1 : h - tr, 0] = _binomial(out[..., 1 : h - tr, 0], -1)
        if tr:
            out[..., h - tr :, 1 : w - tc] = _binomial(out[..., h - tr :, 1 : w - tc], -1)
        if tc:
            out[..., 1 : h - tr, w - tc :] = _binomial(out[..., 1 : h - tr, w - tc :], -2)
    return out


def _finish_gain(log_gain: torch.Tensor, frequency: torch.Tensor, ramp, clip) -> torch.Tensor:
    """``exp(ramp * log_gain)`` clipped; ``ramp`` = ``(start, end)`` in cycles per short side or None."""
    if ramp is not None:
        log_gain = frequency_ramp(frequency, float(ramp[0]), float(ramp[1])) * log_gain
    gain = torch.exp(log_gain)
    if clip is not None:
        low, high = float(clip[0]), float(clip[1])
        if not 0.0 <= low <= high:
            raise ValueError(f"clip must be (low, high) with 0 <= low <= high, got {clip}")
        gain = gain.clamp(low, high)
    return gain


def _map_pair(
    source_map: torch.Tensor, target_map: torch.Tensor, spatial: int = 2
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    source = torch.as_tensor(source_map, dtype=_F64)
    target = torch.as_tensor(target_map, dtype=_F64)
    if source.ndim < spatial or target.ndim != source.ndim or tuple(source.shape[:-2]) != tuple(target.shape[:-2]):
        raise ValueError(f"power maps do not match: source {tuple(source.shape)}, target {tuple(target.shape)}")
    h, w = int(source.shape[-2]), int(source.shape[-1])
    big_h, big_w = int(target.shape[-2]), int(target.shape[-1])
    if big_h < h or big_w < w or big_h * big_w == h * w:
        raise ValueError(f"the target map ({big_h}, {big_w}) must be larger than the source map ({h}, {w})")
    if not bool((source > 0).all()) or not bool((target > 0).all()):
        raise ValueError("power maps must be positive")
    return source, target, (big_h * big_w) / (h * w)


def channel_match_gain(
    source_map: torch.Tensor,
    target_map: torch.Tensor,
    *,
    smooth: int = 2,
    top: Tuple[int, int] = (1, 1),
    ramp: Optional[Tuple[float, float]] = None,
    clip: Optional[Tuple[float, float]] = CHANNEL_GAIN_CLIP,
) -> torch.Tensor:
    """ "Channel power match": the gain that gives the carried clean part of every channel, at every DCT
    coefficient, the power a native sample of the larger grid has there.

    ``source_map`` ``(C, h, w)`` and ``target_map`` ``(C, H2, W2)`` are native power maps of the two grids
    (:func:`dct_power_map`). The carried coefficient ``(ky, kx)`` keeps its index, i.e. its frequency in cycles
    per frame, and an expansion multiplies the clean picture's coefficients by ``r`` (``r^2 = H2 W2 / (h w)``), so

        ``G_c(ky, kx) = sqrt(P_target,c(ky, kx) / (r^2 * P_source,c(ky, kx)))``

    The logarithm of that ratio is smoothed (:func:`smooth_dct_plane` with ``smooth`` passes; the last ``top``
    rows / columns of the SOURCE block, where a grid-locked pattern sits, are smoothed along their own line
    only), optionally faded in with ``ramp = (start, end)`` in cycles per short side (gain 1 below ``start``,
    the full gain from ``end`` on, ``exp(ramp * log G)`` in between), clipped to ``clip``, and the DC
    coefficient is set to 1. Returns float64 ``(C, h, w)``.
    """
    source, target, area = _map_pair(source_map, target_map)
    h, w = int(source.shape[-2]), int(source.shape[-1])
    log_ratio = torch.log(target[..., :h, :w]) - torch.log(source) - math.log(area)
    log_gain = 0.5 * smooth_dct_plane(log_ratio, smooth, top)
    gain = _finish_gain(log_gain, dct_radial_frequency(h, w), ramp, clip)
    gain[..., 0, 0] = 1.0
    return gain


def _radial_to_plane(values: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Per-bin values ``(..., bins)`` (bin ``i`` = frequency ``i + 1`` cycles per short side) laid over the DCT
    plane of a ``height x width`` grid by linear interpolation in the frequency; held at the first bin below
    frequency 1 and at the last bin above it. Returns ``(..., height, width)``."""
    bins = int(values.shape[-1])
    position = (dct_radial_frequency(height, width) - 1.0).clamp(0.0, float(bins - 1))
    lower = position.floor().to(torch.int64).clamp(max=bins - 1)
    upper = (lower + 1).clamp(max=bins - 1)
    fraction = position - lower.to(_F64)
    return values[..., lower] * (1.0 - fraction) + values[..., upper] * fraction


def channel_match_gain_radial(
    source_map: torch.Tensor,
    target_map: torch.Tensor,
    *,
    ramp: Optional[Tuple[float, float]] = None,
    clip: Optional[Tuple[float, float]] = CHANNEL_GAIN_CLIP,
) -> torch.Tensor:
    """The radial version of :func:`channel_match_gain`: one gain per channel and radial frequency,

        ``G_c(w) = sqrt(P_target,c(w) / (r^2 * P_source,c(w)))``

    from the radial spectra of the two maps (:func:`dct_radial_spectrum`, both in cycles per short side, i.e.
    per frame), interpolated linearly in ``w`` (in log space) over the source block. No smoothing is needed (a
    ring holds many coefficients), and nothing is special about the axes or the last row. Returns ``(C, h, w)``.
    """
    source, target, area = _map_pair(source_map, target_map)
    h, w = int(source.shape[-2]), int(source.shape[-1])
    _, source_power = dct_radial_spectrum(source)
    _, target_power = dct_radial_spectrum(target)
    bins = int(source_power.shape[-1])
    log_ratio = torch.log(target_power[..., :bins]) - torch.log(source_power) - math.log(area)
    log_gain = 0.5 * _radial_to_plane(log_ratio, h, w)
    gain = _finish_gain(log_gain, dct_radial_frequency(h, w), ramp, clip)
    gain[..., 0, 0] = 1.0
    return gain


def channel_slope_gain(
    height: int,
    width: int,
    ratio: float,
    slopes: Union[torch.Tensor, Sequence[float]],
    *,
    ramp: Optional[Tuple[float, float]] = (2.0, 4.0),
    clip: Optional[Tuple[float, float]] = CHANNEL_GAIN_CLIP,
) -> torch.Tensor:
    """ "Channel slope law": ``G_c = ratio^(b_c / 2 - 1)`` from frequency ``ramp[1]`` on, 1 up to ``ramp[0]``,
    ``exp(ramp * log G_c)`` in between (frequencies in cycles per short side of the ``height x width`` source
    grid; ``ramp=None``: the gain at every frequency), clipped to ``clip``.

    ``ratio`` is the expansion's ``r = sqrt(N_new / N_old)`` and ``slopes`` the spectral slope ``b_c`` of every
    channel (``P_c(w) ~ w^(-b_c)`` on the full grid). It is the power match for a channel whose native spectrum
    is the same at every grid when the frequency is counted per latent cell, ``P_small(w) = P_full(r w)``:
    then ``P_target / (r^2 P_source) = r^(b_c - 2)``. ``b_c = 2`` is SPEED's premise (gain 1); flatter channels
    are turned down, steeper ones up. Returns float64 ``(C, height, width)``.
    """
    if ratio <= 0.0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    b = torch.as_tensor(slopes, dtype=_F64).flatten()
    frequency = dct_radial_frequency(height, width)
    log_gain = ((0.5 * b - 1.0) * math.log(ratio)).reshape(-1, 1, 1).expand(-1, height, width)
    return _finish_gain(log_gain, frequency, ramp, clip)


def drop_top(gain: torch.Tensor, rows: int = 1, cols: int = 1) -> torch.Tensor:
    """A copy of a gain ``(..., h, w)`` with 0 on its last ``rows`` DCT rows and last ``cols`` DCT columns: the
    grid-locked lines of the carried block are not carried (they restart as noise on the new grid)."""
    h, w = int(gain.shape[-2]), int(gain.shape[-1])
    if not (0 <= rows < h and 0 <= cols < w):
        raise ValueError(f"need 0 <= rows < {h} and 0 <= cols < {w}, got {rows}, {cols}")
    out = torch.as_tensor(gain, dtype=_F64).clone()
    if rows:
        out[..., h - rows :, :] = 0.0
    if cols:
        out[..., :, w - cols :] = 0.0
    return out


def top_move_gain(
    source_map: torch.Tensor,
    target_map: torch.Tensor,
    rows: int = 1,
    cols: int = 1,
    *,
    smooth: int = 2,
    clip: Optional[Tuple[float, float]] = CHANNEL_GAIN_CLIP,
) -> TopMove:
    """The :class:`TopMove` that puts the last rows / columns of the source block on the last rows / columns of
    the target grid at the power the target grid has THERE:

        ``row_gain_c(j, kx) = sqrt(P_target,c(H2 - rows + j, kx) / (r^2 * P_source,c(h - rows + j, kx)))``

    and the same for the columns and the corner. Smoothed along the line (``smooth`` passes, the first entry
    of a line, its crossing with column 0 / row 0, left as it is) and clipped.
    """
    source, target, area = _map_pair(source_map, target_map)
    h, w = int(source.shape[-2]), int(source.shape[-1])
    big_h, big_w = int(target.shape[-2]), int(target.shape[-1])
    if not (0 <= rows < h and 0 <= cols < w) or rows + cols == 0:
        raise ValueError(f"need 0 <= rows < {h}, 0 <= cols < {w} and at least one of them, got {rows}, {cols}")

    def line(target_part: torch.Tensor, source_part: torch.Tensor, dim: Optional[int]) -> torch.Tensor:
        log_gain = 0.5 * (torch.log(target_part) - torch.log(source_part) - math.log(area))
        if dim is not None and log_gain.shape[dim] > 2:
            rest = log_gain.narrow(dim, 1, log_gain.shape[dim] - 1)
            for _ in range(int(smooth)):
                rest = _binomial(rest, dim)
            log_gain = torch.cat((log_gain.narrow(dim, 0, 1), rest), dim=dim)
        gain = torch.exp(log_gain)
        return gain if clip is None else gain.clamp(float(clip[0]), float(clip[1]))

    row_gain = col_gain = corner_gain = None
    if rows:
        row_gain = line(target[..., big_h - rows :, : w - cols], source[..., h - rows :, : w - cols], -1)
    if cols:
        col_gain = line(target[..., : h - rows, big_w - cols :], source[..., : h - rows, w - cols :], -2)
    if rows and cols:
        corner_gain = line(target[..., big_h - rows :, big_w - cols :], source[..., h - rows :, w - cols :], None)
    return TopMove(int(rows), int(cols), row_gain, col_gain, corner_gain)


def token_match_gain(
    source_map: torch.Tensor,
    target_map: torch.Tensor,
    *,
    per_class: bool = False,
    mean_gain: Optional[float] = None,
    smooth: int = 2,
    ramp: Optional[Tuple[float, float]] = None,
    clip: Optional[Tuple[float, float]] = CHANNEL_GAIN_CLIP,
) -> torch.Tensor:
    """The gain of :func:`token_lift` that gives every token feature of every channel the power a native sample
    of the larger grid has in it: ``source_map`` ``(C, 4, h_tok, w_tok)`` and ``target_map`` ``(C, 4, H_tok,
    W_tok)`` from :func:`token_power_map`,

        ``G_c,f(ky, kx) = sqrt(P_target,c,f(ky, kx) / (r^2 * P_source,c,f(ky, kx)))``

    on the token DCT plane, smoothed (:func:`smooth_dct_plane`, no special last row), optionally faded in with
    ``ramp`` (the MEAN feature only; token DCT index ``k`` is ``k / 2`` cycles per frame side as on the latent
    grid) and clipped. The DC coefficient of the mean feature is 1; the DC coefficients of the three detail
    features are kept (they are the patterns that are the same in every token).

    per_class  one number per (channel, feature) instead: ``sqrt(sum P_target / (r^2 * sum P_source))`` over the
               source block, clipped; returned as ``(C, 4, 1, 1)``.
    mean_gain  if given, the mean feature gets this gain everywhere (1.0: only the details are matched).

    Returns float64 ``(C, 4, h_tok, w_tok)`` or ``(C, 4, 1, 1)``.
    """
    source, target, area = _map_pair(source_map, target_map)
    if source.ndim < 3 or source.shape[-3] != 4:
        raise ValueError(f"token power maps must be (C, 4, h_tok, w_tok), got {tuple(source.shape)}")
    h, w = int(source.shape[-2]), int(source.shape[-1])
    low = target[..., :h, :w]
    if per_class:
        log_gain = 0.5 * (
            torch.log(low.sum(dim=(-2, -1), keepdim=True))
            - torch.log(source.sum(dim=(-2, -1), keepdim=True))
            - math.log(area)
        )
        gain = _finish_gain(log_gain, torch.zeros(1, 1, dtype=_F64), None, clip)
    else:
        log_gain = 0.5 * smooth_dct_plane(torch.log(low) - torch.log(source) - math.log(area), smooth, (0, 0))
        frequency = dct_radial_frequency(h, w)
        if ramp is not None:
            fade = torch.ones((4, h, w), dtype=_F64)
            fade[0] = frequency_ramp(frequency, float(ramp[0]), float(ramp[1]))
            log_gain = fade * log_gain
        gain = _finish_gain(log_gain, frequency, None, clip)
        gain[..., 0, 0, 0] = 1.0
    if mean_gain is not None:
        gain = gain.clone()
        gain[..., 0, :, :] = float(mean_gain)
    return gain


def spectral_resize(x: torch.Tensor, new_hw: Tuple[int, int]) -> torch.Tensor:
    """Noise-free DCT resize of ``(..., h, w)`` to ``(..., H2, W2)``: crop or zero-pad the coefficient block.

    Scaled by ``sqrt(H2 * W2 / (h * w))`` so a constant stays the same constant (the same picture on another
    grid). Growing gives a band-limited interpolation; shrinking drops the frequencies the small grid cannot
    hold. Each axis may grow or shrink on its own. Returns x's dtype.
    """
    if x.ndim < 2:
        raise ValueError("x needs at least the two spatial axes")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    new_h, new_w = int(new_hw[0]), int(new_hw[1])
    if new_h < 1 or new_w < 1:
        raise ValueError(f"target size must be positive, got {new_hw!r}")
    coefficients = dct2(x)
    out = torch.zeros((*x.shape[:-2], new_h, new_w), dtype=_F64)
    keep_h, keep_w = min(h, new_h), min(w, new_w)
    out[..., :keep_h, :keep_w] = coefficients[..., :keep_h, :keep_w]
    out = idct2(out * math.sqrt((new_h * new_w) / (h * w)))
    return out.to(x.dtype if x.is_floating_point() else _F64)


# ------------------------------------------------------------------------------------------------- Spectrum measurement


class PowerLawFit(NamedTuple):
    A: float
    beta: float
    r2: float


def radial_bin_index(height: int, width: int) -> torch.Tensor:
    """Radial bin of every 2-D FFT coefficient of an ``height x width`` slice, int64 ``[height, width]``.

    The radius is physical, in cycles per SHORT side: ``sqrt((kx * short / width)^2 + (ky * short / height)^2)``
    for integer ``kx``, ``ky`` (cycles per frame width / height), so a pattern has the same frequency whether
    it runs along the short or the long side. The bin is the radius rounded to the nearest integer.
    """
    short = min(height, width)
    ky = torch.fft.fftfreq(height, d=1.0 / height, dtype=_F64) * (short / height)
    kx = torch.fft.fftfreq(width, d=1.0 / width, dtype=_F64) * (short / width)
    radius = torch.sqrt(ky.unsqueeze(1) ** 2 + kx.unsqueeze(0) ** 2)
    return torch.floor(radius + 0.5).to(torch.int64)


def spatial_power_spectrum(latents: torch.Tensor, chunk: int = 2048) -> Tuple[torch.Tensor, torch.Tensor]:
    """Radially binned spatial power spectrum of latents ``(..., H, W)``, e.g. ``(clips, C, T, H, W)``.

    Each slice is centred, transformed with the orthonormal 2-D FFT, and ``|X|^2`` is averaged over all
    coefficients of a radial bin (:func:`radial_bin_index`) and over every leading axis (clips, channels,
    frames). Bins are the integers 1 to ``min(H, W) // 2`` (the Nyquist index of the short side); the zero
    frequency and the corners beyond the last bin are left out. Unit white noise gives 1 in every bin.

    Give normalised clean latents before patching. To average over more clips than fit in memory, average
    the returned ``power`` of equally shaped batches.

    Returns ``(freqs, power)``, float64, both of length ``min(H, W) // 2``.
    """
    if latents.ndim < 2:
        raise ValueError("latents need at least the two spatial axes")
    height, width = int(latents.shape[-2]), int(latents.shape[-1])
    nyquist = min(height, width) // 2
    if nyquist < 1:
        raise ValueError(f"grid {height}x{width} is too small for a spectrum")
    slices = latents.reshape(-1, height, width)
    total = torch.zeros(height * width, dtype=_F64)
    for start in range(0, slices.shape[0], chunk):
        part = slices[start : start + chunk].to(_F64)
        part = part - part.mean(dim=(-2, -1), keepdim=True)  # centring only changes the zero frequency
        power = torch.fft.fft2(part, norm="ortho").abs().square()
        total += power.reshape(-1, height * width).sum(dim=0)
    mean_power = total / slices.shape[0]

    bins = radial_bin_index(height, width).reshape(-1)
    keep = (bins >= 1) & (bins <= nyquist)
    sums = torch.zeros(nyquist + 1, dtype=_F64).index_add_(0, bins[keep], mean_power[keep])
    counts = torch.bincount(bins[keep], minlength=nyquist + 1).to(_F64)
    freqs = torch.arange(1, nyquist + 1, dtype=_F64)
    return freqs, sums[1:] / counts[1:]


def temporal_power_spectrum(
    latents: torch.Tensor, time_dim: int = 2, chunk: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Temporal power spectrum of latents ``(clips, C, T, H, W)`` (``time_dim`` = the frame axis).

    Each (clip, channel, position) time series is centred and transformed with the orthonormal 1-D FFT;
    ``|X|^2`` is averaged over clips, channels and positions. Bins are ``v = 1 .. T // 2`` cycles per clip.
    Unit white noise gives 1 in every bin. The frames are taken as evenly spaced.

    Returns ``(freqs, power)``, float64, both of length ``T // 2``.
    """
    if latents.ndim < 2:
        raise ValueError("latents need a clip axis in front and a frame axis")
    time_dim = time_dim % latents.ndim
    if time_dim == 0:
        raise ValueError("axis 0 is the clip axis; the frame axis must be another one")
    frames = int(latents.shape[time_dim])
    nyquist = frames // 2
    if nyquist < 1:
        raise ValueError(f"{frames} frames are too few for a spectrum")
    total = torch.zeros(frames, dtype=_F64)
    lines = 0
    for start in range(0, latents.shape[0], chunk):
        part = latents[start : start + chunk].to(_F64)
        part = part - part.mean(dim=time_dim, keepdim=True)  # centring only changes the zero frequency
        power = torch.fft.fft(part, dim=time_dim, norm="ortho").abs().square()
        power = power.movedim(time_dim, -1).reshape(-1, frames)
        total += power.sum(dim=0)
        lines += power.shape[0]
    freqs = torch.arange(1, nyquist + 1, dtype=_F64)
    return freqs, (total / lines)[1 : nyquist + 1]


def fit_power_law(
    freqs: Union[torch.Tensor, Sequence[float]],
    power: Union[torch.Tensor, Sequence[float]],
    w_min: float = 1.0,
    w_max: Optional[float] = None,
) -> PowerLawFit:
    """Least-squares fit of ``log(power) = log(A) - beta * log(freq)`` over ``w_min <= freq <= w_max``.

    Defaults fit from frequency 1 to the last frequency given (the Nyquist index when the arrays come from
    the two spectrum functions), every bin with equal weight. Returns ``(A, beta, r2)``, ``r2`` in log space.
    """
    f = torch.as_tensor(freqs, dtype=_F64).flatten()
    p = torch.as_tensor(power, dtype=_F64).flatten()
    if f.shape != p.shape:
        raise ValueError("freqs and power must have the same length")
    keep = (f >= w_min) & (p > 0)
    if w_max is not None:
        keep &= f <= w_max
    if int(keep.sum()) < 2:
        raise ValueError("need at least two positive points in the fit range")
    x, y = torch.log(f[keep]), torch.log(p[keep])
    x_mean, y_mean = x.mean(), y.mean()
    sxx = ((x - x_mean) ** 2).sum()
    if float(sxx) <= 0.0:
        raise ValueError("need at least two different frequencies in the fit range")
    slope = ((x - x_mean) * (y - y_mean)).sum() / sxx
    intercept = y_mean - slope * x_mean
    residual = ((y - (intercept + slope * x)) ** 2).sum()
    spread = ((y - y_mean) ** 2).sum()
    r2 = 1.0 - float(residual / spread) if float(spread) > 0.0 else 1.0
    return PowerLawFit(float(torch.exp(intercept)), float(-slope), r2)


# ------------------------------------ Per-channel measurement on the DCT plane (the tables of the clean-part hand-over)


def _mean_all_but(values: torch.Tensor, keep: Sequence[int]) -> torch.Tensor:
    keep = sorted(d % values.ndim for d in keep)
    drop = [d for d in range(values.ndim) if d not in keep]
    return values.mean(dim=drop) if drop else values


def dct_power_map(latents: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
    """Per-channel power on the DCT plane: the square of the orthonormal 2-D DCT coefficients of ``(..., H, W)``
    latents, averaged over every axis but ``channel_dim`` and the two spatial ones (clips, frames). For
    ``(clips, C, T, H, W)`` it returns float64 ``(C, H, W)``. Unit white noise gives 1 everywhere. Nothing is
    centred: entry ``(0, 0)`` holds the squared mean level times ``H * W``."""
    if latents.ndim < 3:
        raise ValueError("latents need a channel axis and the two spatial axes")
    channel = channel_dim % latents.ndim
    if channel >= latents.ndim - 2:
        raise ValueError("channel_dim must not be a spatial axis")
    return _mean_all_but(dct2(latents).square(), (channel, -2, -1))


def token_power_map(latents: torch.Tensor, channel_dim: int = 1) -> torch.Tensor:
    """Per-channel power of the token features on the token DCT plane: :func:`token_features` of ``(..., H, W)``
    latents, orthonormal 2-D DCT on the token grid, squared, averaged over every axis but ``channel_dim``, the
    feature axis and the two token axes. For ``(clips, C, T, H, W)``: float64 ``(C, 4, H / 2, W / 2)`` in the
    order :data:`TOKEN_FEATURES`. Unit white noise gives 1 everywhere."""
    if latents.ndim < 3:
        raise ValueError("latents need a channel axis and the two spatial axes")
    channel = channel_dim % latents.ndim
    if channel >= latents.ndim - 2:
        raise ValueError("channel_dim must not be a spatial axis")
    return _mean_all_but(dct2(token_features(latents)).square(), (channel, -3, -2, -1))


def dct_radial_spectrum(power_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Radial version of a DCT power map ``(..., H, W)``: the mean over all coefficients whose radial frequency
    (:func:`dct_radial_frequency`, cycles per short side) rounds to the same integer. Bins are 1 to the largest
    one the plane holds (the corners reach about 1.41 times the Nyquist index ``min(H, W) / 2``; bins above it
    hold corner coefficients only). The DC coefficient and the few coefficients below frequency 0.5 are left
    out. Returns ``(freqs, power)`` with ``power`` float64 ``(..., bins)``."""
    values = torch.as_tensor(power_map, dtype=_F64)
    height, width = int(values.shape[-2]), int(values.shape[-1])
    bins = torch.floor(dct_radial_frequency(height, width) + 0.5).to(torch.int64).reshape(-1)
    top = int(bins.max())
    if top < 1:
        raise ValueError(f"grid {height}x{width} is too small for a radial spectrum")
    flat = values.reshape(*values.shape[:-2], height * width)
    sums = torch.zeros((*values.shape[:-2], top + 1), dtype=_F64).index_add_(-1, bins, flat)
    counts = torch.bincount(bins, minlength=top + 1).to(_F64)
    return torch.arange(1, top + 1, dtype=_F64), sums[..., 1:] / counts[1:]


def fit_channel_slopes(
    power_map: torch.Tensor, w_min: float = 8.0, w_max: Optional[float] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Spectral slope ``b_c`` of every channel of a DCT power map ``(C, H, W)``: :func:`fit_power_law` on the
    channel's radial spectrum (:func:`dct_radial_spectrum`) over ``w_min <= w <= w_max`` (default: up to the
    Nyquist index ``min(H, W) / 2``). Returns ``(slopes, r2)``, float64 ``(C,)`` each."""
    values = torch.as_tensor(power_map, dtype=_F64)
    if values.ndim != 3:
        raise ValueError(f"the power map must be (C, H, W), got {tuple(values.shape)}")
    if w_max is None:
        w_max = min(int(values.shape[-2]), int(values.shape[-1])) / 2.0
    freqs, power = dct_radial_spectrum(values)
    fits = [fit_power_law(freqs, power[channel], w_min, w_max) for channel in range(values.shape[0])]
    return (
        torch.tensor([fit.beta for fit in fits], dtype=_F64),
        torch.tensor([fit.r2 for fit in fits], dtype=_F64),
    )
