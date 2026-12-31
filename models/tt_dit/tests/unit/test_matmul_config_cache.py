# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

import ttnn

from ...utils import matmul

M, K, N = 32 * 1003, 32 * 9, 32 * 11


def test_fused_mmrs_resolution_is_cached_until_registered(monkeypatch) -> None:
    monkeypatch.setattr(matmul, "is_blackhole", lambda: False)
    grid = ttnn.CoreCoord(12, 10)
    assert not matmul.resolves_fused_mmrs_config(M, K, N, grid)

    entry = matmul.FusedMMRSConfig(ttnn.CoreCoord(12, 8), 8, 4, 8, 2, 1, None, 1)
    matmul.register_fused_mmrs_configs({grid: {(M, K, N): entry}})
    try:
        assert matmul.resolves_fused_mmrs_config(M, K, N, grid)
        hits = matmul._resolve_fused_mmrs_config.cache_info().hits
        assert matmul._resolve_fused_mmrs_config(M, K, N, grid, log=False) is entry
        assert matmul._resolve_fused_mmrs_config.cache_info().hits == hits + 1
    finally:
        del matmul.fused_mmrs_configs[grid][(M, K, N)]
        matmul._resolve_fused_mmrs_config.cache_clear()
