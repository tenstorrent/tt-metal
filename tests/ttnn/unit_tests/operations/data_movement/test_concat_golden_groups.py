# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def grouped_concat_reference(a, b, groups):
    a_chunks = torch.chunk(a, groups, dim=-1)
    b_chunks = torch.chunk(b, groups, dim=-1)
    return torch.cat([part for pair in zip(a_chunks, b_chunks) for part in pair], dim=-1)


def test_concat_golden_groups_rank_4_control():
    golden = ttnn.get_golden_function(ttnn.concat)
    a = torch.arange(32, dtype=torch.float32).reshape(1, 1, 4, 8)
    b = a + 1000.0
    assert torch.equal(golden([a, b], dim=-1, groups=2), grouped_concat_reference(a, b, 2))


def test_concat_golden_groups_rank_2():
    golden = ttnn.get_golden_function(ttnn.concat)
    a = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    b = a + 1000.0
    assert torch.equal(golden([a, b], dim=-1, groups=2), grouped_concat_reference(a, b, 2))


def test_concat_golden_groups_rank_3():
    golden = ttnn.get_golden_function(ttnn.concat)
    a = torch.arange(128, dtype=torch.float32).reshape(2, 4, 16)
    b = 1000.0 + torch.arange(64, dtype=torch.float32).reshape(2, 4, 8)
    assert torch.equal(golden([a, b], dim=-1, groups=2), grouped_concat_reference(a, b, 2))
