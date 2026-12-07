# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The checks of the VAE's shard-local (`hw_local`) path that run before any device op."""

from types import SimpleNamespace

from ...models.vae.vae import VaeContext, _sdpa_config_for_rows, _VaeSpatial2dGroupNorm


def test_hw_local_needs_full_channels(expect_error) -> None:
    with expect_error(ValueError, r"hw_local needs full channels per device \(tp_axis None\)"):
        VaeContext(device=None, tp_axis=0, ccl_manager=None, hw_local=True)


def test_sdpa_query_rows_must_fill_tiles(expect_error) -> None:
    with expect_error(AssertionError, "SDPA query rows 48 must be a multiple of 32"):
        _sdpa_config_for_rows(SimpleNamespace(q_chunk_size=256), 48)


def test_2d_group_norm_shard_must_fill_tiles(expect_error) -> None:
    norm = _VaeSpatial2dGroupNorm.__new__(_VaeSpatial2dGroupNorm)  # no device: the check runs first
    with expect_error(AssertionError, "local shard 3 x 5 must hold a multiple of 32 rows"):
        norm.forward(SimpleNamespace(shape=(1, 3, 5, 64)))
