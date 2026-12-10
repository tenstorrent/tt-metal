# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Accuracy of a device result against its golden, shared by op and model tests (no ttnn).

Every function takes ``(expected, actual)`` in that order. ``measure_accuracy`` returns an ``Accuracy`` result and never
raises for a failed gate; ``assert_accurate`` and ``assert_equal`` raise ``AssertionError``. ``ValueError`` means misuse
(an argument the caller got wrong), never a bad result.

Metrics are computed in FP64. ``slice_dim`` is the one dimension kept: one value per index along it, every other
dimension reduced; ``None`` scores the whole tensor. To keep two dimensions, reshape them into one first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from loguru import logger

from models.demos.common.prefill.long_context_accuracy.windowed_errors import nrmse_floor

__all__ = ["Accuracy", "measure_accuracy", "assert_accurate", "assert_equal", "pcc", "nrmse", "gain"]


@dataclass(frozen=True)
class Accuracy:
    """What ``measure_accuracy`` measured: the worst slice of each metric and every failed gate.

    The metrics are NaN when the metadata or finiteness check failed, since no metric is defined then.
    """

    pcc: float
    nrmse: float
    gain: float
    linf: float
    failures: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """Whether every requested gate passed."""
        return not self.failures


def _finiteness(name: str, tensor: torch.Tensor) -> tuple[list[str], str]:
    element_count = tensor.numel()
    nan_count = int(torch.isnan(tensor).sum().item()) if tensor.dtype.is_floating_point else 0
    positive_inf_count = int(torch.isposinf(tensor).sum().item()) if tensor.dtype.is_floating_point else 0
    negative_inf_count = int(torch.isneginf(tensor).sum().item()) if tensor.dtype.is_floating_point else 0
    non_finite_count = nan_count + positive_inf_count + negative_inf_count
    summary = (
        f"{name} finiteness: non_finite={non_finite_count}/{element_count}, "
        f"nan={nan_count}/{element_count}, +inf={positive_inf_count}/{element_count}, "
        f"-inf={negative_inf_count}/{element_count}"
    )
    failures = [] if non_finite_count == 0 else [summary]
    return failures, summary


def _metadata_failures(name: str, expected: torch.Tensor, actual: torch.Tensor) -> list[str]:
    failures = []
    if expected.shape != actual.shape:
        failures.append(f"{name} shape {tuple(actual.shape)} != {tuple(expected.shape)}")
    if expected.dtype != actual.dtype:
        failures.append(f"{name} dtype {actual.dtype} != {expected.dtype}")
    return failures


def _as_float64(name: str, tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach().to(torch.float64)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} has {int((~torch.isfinite(tensor)).sum())} non-finite values")
    return tensor


def _kept_dim(ndim: int, slice_dim: int | None) -> int | None:
    """``slice_dim`` as a non-negative dimension, ``None`` for the whole tensor; ``ValueError`` when out of range."""
    if slice_dim is None:
        return None
    if not -ndim <= slice_dim < ndim:
        raise ValueError(f"slice_dim {slice_dim} is out of range for a {ndim}-d tensor")
    return slice_dim % ndim


def _metric_inputs(
    expected: torch.Tensor, actual: torch.Tensor, slice_dim: int | None
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """FP64 copies of a checked pair and the dimensions a metric reduces over."""
    if expected.shape != actual.shape:
        raise ValueError(f"actual shape {tuple(actual.shape)} != expected shape {tuple(expected.shape)}")
    expected = _as_float64("expected", expected)
    actual = _as_float64("actual", actual)
    kept = _kept_dim(expected.ndim, slice_dim)
    return expected, actual, tuple(dim for dim in range(expected.ndim) if dim != kept)


def _sum(tensor: torch.Tensor, reduce: tuple[int, ...]) -> torch.Tensor:
    return tensor.sum(dim=reduce) if reduce else tensor  # sum(dim=()) would sum the whole tensor, not nothing


def _flat_pcc(expected: torch.Tensor, actual: torch.Tensor) -> float:
    if torch.equal(expected, actual):
        return 1.0
    expected_centered = expected - expected.mean()
    actual_centered = actual - actual.mean()
    denominator = torch.linalg.vector_norm(expected_centered) * torch.linalg.vector_norm(actual_centered)
    if denominator == 0:
        return float(torch.allclose(expected, actual, rtol=1e-5, atol=1e-4))
    return float(torch.dot(expected_centered, actual_centered) / denominator)


def pcc(expected: torch.Tensor, actual: torch.Tensor, *, slice_dim: int | None = None) -> torch.Tensor:
    """Pearson correlation in FP64: a 0-d tensor, or one value per index along ``slice_dim``.

    A correlation: it catches a structurally wrong result but stays near 1 under a uniform scale error. Identical
    tensors score 1. When either side has zero variance the correlation is undefined, and the score is 1 if the two
    are close (``rtol=1e-5``, ``atol=1e-4``) and 0 otherwise. Raises ``ValueError`` on a shape mismatch or a
    non-finite value.
    """
    expected, actual, reduce = _metric_inputs(expected, actual, slice_dim)
    if slice_dim is None:
        return torch.tensor(_flat_pcc(expected.reshape(-1), actual.reshape(-1)), dtype=torch.float64)
    kept = slice_dim % expected.ndim
    expected_slices = expected.movedim(kept, 0).reshape(expected.shape[kept], -1)
    actual_slices = actual.movedim(kept, 0).reshape(actual.shape[kept], -1)
    return torch.tensor([_flat_pcc(e, a) for e, a in zip(expected_slices, actual_slices)], dtype=torch.float64)


def nrmse(
    expected: torch.Tensor, actual: torch.Tensor, *, slice_dim: int | None = None, floor: float | None = None
) -> torch.Tensor:
    """Normalized RMS error ``‖actual − expected‖₂ / ‖expected‖₂`` in FP64: a 0-d tensor, or one value per index along
    ``slice_dim``.

    NRMSE grows with the error's energy, so it sees the scale errors and precision regressions PCC misses. A slice
    whose expected norm is near zero would report its own magnitude, so each denominator is floored at ``floor``; by
    default ``nrmse_floor`` of this tensor's slice norms, which is right when ``expected`` is the whole golden. Score
    a window of a longer golden with the whole golden's floor, so a slice scores the same in any window. A slice with
    zero expected norm and no floor is 0 when it matches exactly and inf otherwise. Raises ``ValueError`` on a shape
    mismatch or a non-finite value.
    """
    expected, actual, reduce = _metric_inputs(expected, actual, slice_dim)
    error = _sum((actual - expected).square(), reduce).sqrt()
    norm = _sum(expected.square(), reduce).sqrt()
    floor = nrmse_floor(norm) if floor is None else floor
    return torch.where(error == 0, torch.zeros_like(error), error / norm.clamp_min(floor))


def gain(expected: torch.Tensor, actual: torch.Tensor, *, slice_dim: int | None = None) -> torch.Tensor:
    """Fitted gain ``<actual, expected> / <expected, expected>`` in FP64: the scale that best maps ``expected`` onto
    ``actual``, a 0-d tensor or one value per index along ``slice_dim``.

    1 when the result has the golden's scale. It isolates a uniform scale error, which leaves PCC at 1 and adds to an
    NRMSE whose bar must also hold the result's own noise. A slice with zero expected norm scores 1 when it matches
    exactly and inf otherwise. Raises ``ValueError`` on a shape mismatch or a non-finite value.
    """
    expected, actual, reduce = _metric_inputs(expected, actual, slice_dim)
    cross = _sum(actual * expected, reduce)
    norm = _sum(expected.square(), reduce)
    exact = _sum((actual - expected).square(), reduce) == 0
    return torch.where(
        norm == 0, torch.where(exact, 1.0, math.inf), cross / norm.clamp_min(torch.finfo(norm.dtype).tiny)
    )


def _relative_linf(expected: torch.Tensor, actual: torch.Tensor, slice_dim: int | None) -> torch.Tensor:
    """``max|actual − expected| / RMS(expected)`` in FP64 per slice; zero golden RMS gives 0 when exact, else inf."""
    expected, actual, reduce = _metric_inputs(expected, actual, slice_dim)
    difference = (actual - expected).abs()
    peak = difference.amax(dim=reduce) if reduce else difference
    rms = expected.square().mean(dim=reduce).sqrt() if reduce else expected.abs()
    return torch.where(peak == 0, torch.zeros_like(peak), peak / rms)


def _worst(values: torch.Tensor, *, highest: bool) -> tuple[float, int | None]:
    """The worst value and, when there is more than one slice, its index."""
    if values.ndim == 0:
        return float(values), None
    index = int(values.argmax() if highest else values.argmin())
    return float(values[index]), index


def measure_accuracy(
    expected: torch.Tensor,
    actual: torch.Tensor,
    *,
    name: str,
    pcc_threshold: float | None,
    nrmse_threshold: float | None,
    gain_band: tuple[float, float] | None = None,
    linf_threshold: float | None = None,
    slice_dim: int | None = None,
) -> Accuracy:
    """Check metadata and finiteness, then measure PCC, NRMSE, fitted gain and relative L-inf against their thresholds.

    Never raises for a failed gate: a shape or dtype mismatch or a non-finite value is a failure with NaN metrics, and
    each metric past its threshold is a failure. With ``slice_dim`` every metric is per slice and the gates apply to
    the worst slice, so one drifting head or row is not averaged away; a failure names that slice ("at slice 117 of
    2048 along dim 0"). One call is one granularity: to gate PCC and NRMSE on different slices, make two calls, each
    skipping the other metric with ``None``. The whole-tensor value of a metric gated per slice is not reported here;
    log ``nrmse(expected, actual)`` beside it when it helps interpretation.

    - PCC is gated at ``pcc_threshold``; ``None`` skips it explicitly. It catches a structurally wrong result but stays near 1 under a uniform scale
      error (a state decayed 5% too much keeps PCC 1.0).
    - NRMSE (``nrmse``) is gated at ``nrmse_threshold``; ``None`` skips it explicitly. It sees scale errors and
      precision regressions.
    - The fitted gain (``gain``) is always measured and gated only at ``gain_band``: every slice's gain must stay in
      ``[low, high]``, a band around the measured clean gains (they need not straddle 1). Pass it where a scale can
      move (a norm weight, a softmax scale, a dequantised expert): a 3% scale on a result whose clean NRMSE is 0.07
      adds little to its NRMSE and leaves PCC at 1. The reported gain is the slice farthest from 1.
    - Relative L-inf, ``max|actual − expected| / RMS(expected)``, is always measured and gated only at
      ``linf_threshold``. PCC and NRMSE both average: eleven wrong rows in 1280 held PCC at 0.9996 and lifted NRMSE
      only from 1.3e-2 to 1.6e-2, inside the BF16 output's own noise, while relative L-inf went from 1.6e-2 when
      correct to 1.3e-1 - 2.7e-1 when a few rows were fed the wrong carry. A peak over an RMS depends on how
      concentrated the signal is (correct runs spanned 1.4e-2 on a convolution carry to 1.6e+0 on a recurrent state),
      so it has no default.

    Thresholds belong to the call site and are measured, not guessed: whoever sets or changes one measures the clean
    value of that tensor and proposes the threshold and its headroom with that measurement; headroom is decided case by
    case in review. The measurement's provenance (clean value, revision, host, date) goes in the commit message that
    sets the threshold, not in a code comment.
    """
    _kept_dim(expected.ndim, slice_dim)
    if gain_band is not None and not gain_band[0] <= gain_band[1]:
        raise ValueError(f"gain_band {gain_band} has low > high")
    failures = _metadata_failures(name, expected, actual)
    expected_failures, expected_summary = _finiteness(f"{name} expected", expected)
    actual_failures, actual_summary = _finiteness(f"{name} actual", actual)
    failures += expected_failures + actual_failures
    if failures:
        return Accuracy(pcc=math.nan, nrmse=math.nan, gain=math.nan, linf=math.nan, failures=tuple(failures))
    logger.debug(expected_summary)
    logger.debug(actual_summary)

    if expected.numel() == 0:
        pcc_value, pcc_slice, nrmse_value, nrmse_slice, linf_value, linf_slice = 1.0, None, 0.0, None, 0.0, None
        gain_value, gain_slice = 1.0, None
    else:
        pcc_value, pcc_slice = _worst(pcc(expected, actual, slice_dim=slice_dim), highest=False)
        nrmse_value, nrmse_slice = _worst(nrmse(expected, actual, slice_dim=slice_dim), highest=True)
        linf_value, linf_slice = _worst(_relative_linf(expected, actual, slice_dim), highest=True)
        gains = gain(expected, actual, slice_dim=slice_dim)
        _, gain_slice = _worst((gains - 1).abs(), highest=True)
        gain_value = float(gains if gain_slice is None else gains[gain_slice])

    def where(index: int | None) -> str:
        if index is None:
            return ""
        return f" at slice {index} of {expected.shape[slice_dim]} along dim {slice_dim}"

    logger.debug(
        f"{name}: PCC={pcc_value:.6f}{where(pcc_slice)}, NRMSE={nrmse_value:.3e}{where(nrmse_slice)}, "
        f"gain={gain_value:.6f}{where(gain_slice)}, "
        f"rel_Linf={linf_value:.3e}{where(linf_slice)}"
    )
    if pcc_threshold is not None and not pcc_value >= pcc_threshold:
        failures.append(f"{name} PCC {pcc_value:.6f}{where(pcc_slice)} < {pcc_threshold}")
    if nrmse_threshold is not None and not nrmse_value <= nrmse_threshold:
        failures.append(f"{name} NRMSE {nrmse_value:.3e}{where(nrmse_slice)} > {nrmse_threshold:.3e}")
    if gain_band is not None and expected.numel():
        low, high = gain_band
        (lowest, lowest_slice), (highest, highest_slice) = _worst(gains, highest=False), _worst(gains, highest=True)
        if not lowest >= low:
            failures.append(f"{name} gain {lowest:.6f}{where(lowest_slice)} outside [{low}, {high}]")
        if not highest <= high:
            failures.append(f"{name} gain {highest:.6f}{where(highest_slice)} outside [{low}, {high}]")
    if linf_threshold is not None and not linf_value <= linf_threshold:
        failures.append(
            f"{name} relative L-inf {linf_value:.3e}{where(linf_slice)} > {linf_threshold:.3e} -- "
            "a localised fault, typically a few rows given the wrong carry"
        )
    return Accuracy(pcc=pcc_value, nrmse=nrmse_value, gain=gain_value, linf=linf_value, failures=tuple(failures))


def assert_accurate(
    expected: torch.Tensor,
    actual: torch.Tensor,
    *,
    name: str,
    pcc_threshold: float | None,
    nrmse_threshold: float | None,
    gain_band: tuple[float, float] | None = None,
    linf_threshold: float | None = None,
    slice_dim: int | None = None,
) -> None:
    """``measure_accuracy`` that raises ``AssertionError`` with every failure when any gate fails."""
    result = measure_accuracy(
        expected,
        actual,
        name=name,
        pcc_threshold=pcc_threshold,
        nrmse_threshold=nrmse_threshold,
        gain_band=gain_band,
        linf_threshold=linf_threshold,
        slice_dim=slice_dim,
    )
    if not result.ok:
        raise AssertionError("\n".join(result.failures))


def assert_equal(expected: torch.Tensor, actual: torch.Tensor, *, name: str, bitwise: bool = False) -> None:
    """Require the same shape and dtype, finite values, and equal values (``torch.equal``).

    ``bitwise=True`` also requires identical bytes, so ``-0.0`` differs from ``+0.0``.
    """
    failures = _metadata_failures(name, expected, actual)
    failures += _finiteness(f"{name} expected", expected)[0]
    failures += _finiteness(f"{name} actual", actual)[0]
    if expected.shape == actual.shape and expected.dtype == actual.dtype:
        if not torch.equal(expected, actual):
            failures.append(f"{name} values differ")
        elif bitwise:
            expected_bytes = expected.detach().contiguous().reshape(-1).view(torch.uint8)
            actual_bytes = actual.detach().contiguous().reshape(-1).view(torch.uint8)
            if not torch.equal(expected_bytes, actual_bytes):
                failures.append(f"{name} bit patterns differ")
    if failures:
        raise AssertionError("\n".join(failures))
