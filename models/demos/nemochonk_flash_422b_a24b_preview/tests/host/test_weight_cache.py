# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ensure cache hits can only reuse the same checkpoint and device architecture."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.tt.adapter import FlashAdapter
from models.demos.nemochonk_flash_422b_a24b_preview.tt.weight_cache import claim_routed_cache


@pytest.fixture
def checkpoint(tmp_path):
    (tmp_path / "weights").write_bytes(b"first")
    return SimpleNamespace(path=tmp_path, weight_map={"one": "weights", "two": "weights"})


def test_optional_cache(tmp_path, monkeypatch):
    adapter = FlashAdapter()
    monkeypatch.delenv("PREFILL_TTNN_CACHE", raising=False)
    assert adapter.weight_cache_path((4, 4)) is None
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    assert adapter.weight_cache_path((4, 4)) == tmp_path / "mistral_5_flash" / "4x4_sp0"


def test_claim_from_both_ranks(tmp_path, checkpoint, expect_error):
    folder = tmp_path / "cache"

    def claim(_):
        return claim_routed_cache(folder, checkpoint, "blackhole")

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(claim, range(2))) == [folder, folder]
    # A new index order with the same contents is allowed.
    checkpoint.weight_map = dict(reversed(checkpoint.weight_map.items()))
    assert claim(None) == folder
    with expect_error(ValueError, "identity mismatch"):
        claim_routed_cache(folder, checkpoint, "other")
    del checkpoint.weight_map["two"]
    with expect_error(ValueError, "identity mismatch"):
        claim(None)
    checkpoint.weight_map["two"] = "weights"
    (checkpoint.path / "weights").write_bytes(b"replaced")
    with expect_error(ValueError, "identity mismatch"):
        claim(None)


def test_mismatched_cache_fails_before_any_layer_load(tmp_path, checkpoint, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.decoder import FlashDecoderStage

    folder = claim_routed_cache(tmp_path / "cache", checkpoint, "blackhole")
    weights = SimpleNamespace(ckpt=checkpoint, cfg=load_config(Path(__file__).resolve().parents[1] / "fixtures"))
    mesh = SimpleNamespace(arch=lambda: "different")
    with expect_error(ValueError, "identity mismatch"):
        FlashDecoderStage(mesh, weights, 0, users=4, forward_chunks=1, cache_path=folder)


def test_reject_unclaimed_and_broken_sources(tmp_path, checkpoint, expect_error):
    folder = tmp_path / "cache"
    (folder / "expert_order").mkdir(parents=True)
    (folder / "expert_order" / "source.tensorbin").touch()
    with expect_error(ValueError, "without a checkpoint identity"):
        claim_routed_cache(folder, checkpoint, "blackhole")
    (folder / "identity.json").write_text("{}")
    with expect_error(ValueError, "identity mismatch"):
        claim_routed_cache(folder, checkpoint, "blackhole")
