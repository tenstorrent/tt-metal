# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""DBCache's difference mask over the packed rows. CPU-only."""

import torch

from ....pipelines.minimax_h3.dbcache_minimax_h3 import real_rows
from ....pipelines.minimax_h3.packing import padded_sequence_length
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, vsa_min_padded_len

SP_FACTOR = 8


def test_real_rows_dense() -> None:
    logical_n = 2048 + 37
    padded_len = padded_sequence_length(logical_n, SP_FACTOR)
    assert padded_len > logical_n

    mask = real_rows(padded_len, logical_n, None)

    assert mask.shape == (padded_len,)
    assert torch.equal(mask[:logical_n], torch.ones(logical_n))
    assert torch.equal(mask[logical_n:], torch.zeros(padded_len - logical_n))


def test_real_rows_vsa() -> None:
    # Ragged in all three grid dims, so pad rows sit inside tiles as well as in each shard's pad slots.
    segments = (300, 0, 414, (9, 10, 13))
    seq_len = 300 + 414 + 9 * 10 * 13
    geometry = build_vsa_geometry(
        segments, sp_factor=SP_FACTOR, padded_len=vsa_min_padded_len(segments, SP_FACTOR) + SP_FACTOR * 4096
    )

    mask = real_rows(geometry.padded_len, geometry.logical_n, geometry)

    assert mask.shape == (geometry.padded_len,)
    assert torch.equal(mask, geometry.pack_rows(torch.ones(seq_len)))
    assert int(mask.sum()) == seq_len
    pad_rows = torch.nonzero(mask == 0).reshape(-1)
    assert int(pad_rows.min()) < int(torch.nonzero(mask).max()), "the fixture must have interior pad rows"
