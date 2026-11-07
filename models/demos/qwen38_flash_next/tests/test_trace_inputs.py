# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.qwen38_flash_next.tt.trace_prefill import PrefillChunkMetadata


@pytest.mark.parametrize(
    "start,valid_len,chunk_size",
    [
        (0, 2048, 2048),
        (2048, 2048, 2048),
        (4096, 1024, 2048),
        (8192, 1, 2048),
    ],
)
def test_valid_chunk_metadata(start, valid_len, chunk_size):
    meta = PrefillChunkMetadata(start, valid_len, chunk_size)
    assert meta.start == start
    assert meta.valid_len == valid_len


@pytest.mark.parametrize(
    "start,valid_len,chunk_size",
    [
        (-1, 2048, 2048),
        (0, 0, 2048),
        (0, 2049, 2048),
        (0, 1, 0),
    ],
)
def test_invalid_chunk_metadata(start, valid_len, chunk_size, expect_error):
    with expect_error(ValueError, ".*"):
        PrefillChunkMetadata(start, valid_len, chunk_size)
