# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _grad_tensors(seed):
    torch.manual_seed(seed)
    grad = torch.rand(2, 2, dtype=torch.float32)
    a = torch.rand(2, 2, dtype=torch.float32, requires_grad=True)
    b = torch.rand(2, 2, dtype=torch.float32, requires_grad=True)
    c = (torch.rand(2, 2, dtype=torch.float32) + 1.0).requires_grad_(True)
    return grad, a, b, c


def _run_golden(op, seed, use_keyword):
    grad, a, b, c = _grad_tensors(seed)
    golden = ttnn.get_golden_function(op)
    if use_keyword:
        return golden(grad, a, b, c, alpha=0.5)
    return golden(grad, a, b, c, 0.5)


def _assert_keyword_matches_positional(op):
    positional = _run_golden(op, 1, False)
    keyword = _run_golden(op, 1, True)
    grad, a, b, c = _grad_tensors(1)
    legacy = ttnn.get_golden_function(op)(grad, a, b, c, value=0.5)
    for expected, actual in zip(positional, legacy):
        torch.testing.assert_close(actual, expected)
    assert len(positional) == len(keyword) == 3
    for expected, actual in zip(positional, keyword):
        assert torch.equal(expected, actual)


def test_addcmul_bw_golden_positional():
    outputs = _run_golden(ttnn.addcmul_bw, 1, False)
    assert len(outputs) == 3
    assert all(torch.isfinite(output).all() for output in outputs)


def test_addcmul_bw_golden_accepts_alpha_keyword():
    _assert_keyword_matches_positional(ttnn.addcmul_bw)


def test_addcdiv_bw_golden_positional():
    outputs = _run_golden(ttnn.addcdiv_bw, 1, False)
    assert len(outputs) == 3
    assert all(torch.isfinite(output).all() for output in outputs)


def test_addcdiv_bw_golden_accepts_alpha_keyword():
    _assert_keyword_matches_positional(ttnn.addcdiv_bw)
