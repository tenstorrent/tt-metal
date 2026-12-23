# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe.tt_routed_expert import TtRoutedExpert
from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import report_and_clear


@pytest.fixture(autouse=True)
def reset_cache_checker():
    yield
    report_and_clear()


# Host-only, pure filename logic. as_tensor stamps the requested dtype into the tensorbin name, so a
# cache built at bfloat4_b must read as INCOMPLETE for a bfloat8_b request -- otherwise the empty
# placeholder is loaded as the weights and the model reports a cache hit while running on nothing.
# Same reasoning as TtIndexer.check_cache_complete.
def _touch_expert_bin(cache_dir, prefix, local_idx, proj, dtype, layout=ttnn.TILE_LAYOUT):
    # Reproduce the exact name as_tensor writes: core.py appends `_dtype_{dtype.name}_layout_{layout.name}`.
    (cache_dir / f"{prefix}.local_{local_idx}_{proj}_dtype_{dtype.name}_layout_{layout.name}.tensorbin").touch()


def test_routed_expert_check_cache_complete_is_dtype_aware(tmp_path):
    from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker

    prefix, experts_per_chip = "routed_expert", 2

    def write(dtype):
        for f in tmp_path.glob("*.tensorbin"):
            f.unlink()
        for idx in range(experts_per_chip):
            for proj in ("gate", "up", "down"):
                _touch_expert_bin(tmp_path, prefix, idx, proj, dtype)
        init_checker(tmp_path)  # re-scan: the checker caches the directory listing

    # A complete bf4 cache is complete for bf4 ...
    write(ttnn.bfloat4_b)
    assert TtRoutedExpert.check_cache_complete(
        tmp_path, prefix, experts_per_chip, ttnn.bfloat4_b
    ), "bfloat4_b cache must be complete for a bfloat4_b request"

    # ... and NOT for bf8, which is the whole point: the bf8 tensorbins do not exist.
    assert not TtRoutedExpert.check_cache_complete(
        tmp_path, prefix, experts_per_chip, ttnn.bfloat8_b
    ), "bfloat4_b-only cache must fail a bfloat8_b completeness check"

    # A superset cache (both dtypes on disk, as a regenerated cache carries) satisfies either.
    for idx in range(experts_per_chip):
        for proj in ("gate", "up", "down"):
            _touch_expert_bin(tmp_path, prefix, idx, proj, ttnn.bfloat8_b)
    init_checker(tmp_path)
    for dtype in (ttnn.bfloat4_b, ttnn.bfloat8_b):
        assert TtRoutedExpert.check_cache_complete(
            tmp_path, prefix, experts_per_chip, dtype
        ), f"superset cache must stay complete for {dtype.name}"

    # One missing projection at the requested dtype is still incomplete.
    (tmp_path / f"{prefix}.local_1_down_dtype_{ttnn.bfloat8_b.name}_layout_{ttnn.TILE_LAYOUT.name}.tensorbin").unlink()
    init_checker(tmp_path)
    assert not TtRoutedExpert.check_cache_complete(
        tmp_path, prefix, experts_per_chip, ttnn.bfloat8_b
    ), "a missing projection at the requested dtype must read as incomplete"


def test_routed_block_sources_preserve_order_and_fallback(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import device_sources

    prefix = "layer_3.routed_expert"
    expected = []
    for slot in (2, 0):
        for proj in ("gate", "up", "down"):
            stem = f"{prefix}.local_{slot}_{proj}"
            legacy = tmp_path / f"{stem}_dtype_BFLOAT4_B_layout_LEGACY.tensorbin"
            legacy.touch()
            if slot == 2:
                _touch_expert_bin(tmp_path, prefix, slot, proj, ttnn.bfloat4_b)
                expected.append(tmp_path / f"{stem}_dtype_BFLOAT4_B_layout_TILE.tensorbin")
            else:
                expected.append(legacy)

    def load(path, *, device):
        return SimpleNamespace(path=Path(path), memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG)

    monkeypatch.setattr(ttnn, "load_tensor", load)
    sources = device_sources(None, 3, 3, tmp_path, experts=[2, 0])
    assert [source.path for source in sources] == expected
