# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "op_name, expected",
    [
        ("moreh_sum", 276.0),
        ("moreh_mean", 11.5),
        ("moreh_norm", None),
    ],
)
def test_moreh_reduction_golden_dim_none_control(op_name, expected):
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    if op_name == "moreh_norm":
        output = golden(x, 2.0, None)
        expected = torch.linalg.vector_norm(x, ord=2.0)
    else:
        output = golden(x, None)
    assert tuple(output.shape) == (1, 1), f"{op_name} returned shape {output.shape}, expected (1, 1)"
    assert torch.allclose(output.reshape(()), torch.as_tensor(expected)), f"{op_name}: {output} != {expected}"


@pytest.mark.parametrize("op_name", ["moreh_sum", "moreh_mean", "moreh_norm"])
def test_moreh_reduction_golden_accepts_empty_dim(op_name):
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    if op_name == "moreh_norm":
        empty = golden(x, 2.0, [])
        none = golden(x, 2.0, None)
    else:
        empty = golden(x, [])
        none = golden(x, None)
    assert torch.equal(empty, none), f"{op_name}: dim=[] returned {empty}, dim=None returned {none}"
