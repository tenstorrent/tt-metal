# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM 5.3 execution cases."""

from models.demos.deepseek_v3_d_p.tests.prefill_cases.execution import packed_schedule


def packed_forward(chunk):
    """Mix a partial chunk with a real one and replay two consecutive chunks of user 3."""
    lengths = [3 * chunk, chunk + 704, 896, 2 * chunk]
    return packed_schedule(chunk, 4, lengths, ((0, 2, 1), (0, 1, 3, 3), (0,)))
