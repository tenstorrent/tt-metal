# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K2 stream experts, model side (no device): the live rows the MoE block is built for (``model_build.stream_rows``) and the flag read at build."""
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mb


def _o(live, lanes, k=1):
    return SimpleNamespace(live=live, mtp_lanes=lanes, mtp_k=k)


@pytest.mark.parametrize(
    "live,lanes,k,rows",
    [
        (2, True, 1, 4),
        (4, True, 1, 8),
        (8, True, 1, 16),
        (2, False, 1, 2),
        (4, False, 1, 4),
        (16, False, 1, 16),
        (2, True, 3, 8),
        (8, True, 1, 16),
        (16, True, 1, 32),
        (32, False, 1, 32),
    ],
)
def test_stream_rows_supported(live, lanes, k, rows):
    assert mb.stream_rows(_o(live, lanes, k)) == rows


@pytest.mark.parametrize("live,lanes,k", [(4, True, 2), (8, True, 2), (1, False, 1), (6, True, 1)])
def test_stream_rows_unsupported_is_a_build_error(live, lanes, k, expect_error):
    with expect_error(ValueError, match="QWEN4_MOE_STREAM supports"):
        mb.stream_rows(_o(live, lanes, k))


def test_stream_flag_is_read_at_call_time(monkeypatch):
    monkeypatch.delenv("QWEN4_MOE_STREAM", raising=False)
    assert not mb.moe_stream_on()
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    assert mb.moe_stream_on()
