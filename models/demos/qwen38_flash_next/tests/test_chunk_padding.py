# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch

from models.demos.qwen38_flash_next.tt.trace_prefill import SparsePrefillInputs


class FakeModel:
    rows = 8


def test_full_chunk_unchanged():
    inputs = SparsePrefillInputs(FakeModel(), chunk_size=2048)
    tokens = torch.ones(8, 2048, dtype=torch.long)

    padded, valid_len = inputs.prepare_chunk(tokens, 0)

    assert padded.shape == (8, 2048)
    assert valid_len == 2048
    assert torch.equal(padded, tokens)


def test_short_chunk_padded():
    inputs = SparsePrefillInputs(FakeModel(), chunk_size=2048)
    tokens = torch.ones(8, 128, dtype=torch.long)

    padded, valid_len = inputs.prepare_chunk(tokens, 4096)

    assert padded.shape == (8, 2048)
    assert valid_len == 128
    assert torch.equal(padded[:, :128], tokens)
    assert torch.count_nonzero(padded[:, 128:]) == 0


def test_partial_valid_chunk():
    inputs = SparsePrefillInputs(FakeModel(), chunk_size=2048)
    tokens = torch.ones(8, 128, dtype=torch.long)

    padded, valid_len = inputs.prepare_chunk(tokens, 4096, valid_len=104)

    assert padded.shape == (8, 2048)
    assert valid_len == 104


def test_reject_oversized_chunk(expect_error):
    inputs = SparsePrefillInputs(FakeModel(), chunk_size=2048)

    with expect_error(ValueError, "chunk length must be"):
        inputs.prepare_chunk(torch.ones(8, 2176), 0)
