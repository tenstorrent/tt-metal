# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exact numerical comparisons shared by TTNN and model tests."""

import torch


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
