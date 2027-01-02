# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from pathlib import Path

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.prefill_cases import TWO_STAGE_MODELS, get_case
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


@pytest.mark.parametrize("name", TWO_STAGE_MODELS)
def test_checkpoint_cache_identity(tmp_path, name, monkeypatch, expect_error):
    """A partial build may be resumed only by the checkpoint and device that started it."""
    from models.demos.common.prefill.adapter import get_adapter

    case = get_case(name)
    adapter = get_adapter(name)
    monkeypatch.delenv("PREFILL_TTNN_CACHE", raising=False)
    default = Path(adapter.ttnn_cache_default) / case.CACHE_DIR if adapter.ttnn_cache_default else None
    assert adapter.weight_cache_path((4, 4)) == default
    monkeypatch.setenv("PREFILL_TTNN_CACHE", "")
    assert adapter.weight_cache_path((4, 4)) is None
    monkeypatch.setenv("PREFILL_TTNN_CACHE", str(tmp_path))
    monkeypatch.setattr("models.common.utility_functions.is_blackhole", lambda: True)
    monkeypatch.setattr(ttnn, "get_num_devices", lambda: 16)
    cache = adapter.weight_cache_path((4, 4))
    assert cache == tmp_path / case.CACHE_DIR
    a, b = tmp_path / "a", tmp_path / "b"
    index = "consolidated.safetensors.index.json"
    for source in (a, b):
        source.mkdir()
        (source / index).write_text(json.dumps({"weight_map": dict.fromkeys(("one", "two"), "weights")}))
        (source / "weights").write_bytes(source.name.encode())

    tensor = cache / "expert_order" / "source.tensorbin"
    tensor.parent.mkdir(parents=True)
    tensor.touch()
    with expect_error(case.CACHE_ERROR, case.MISSING_MARKER):
        case.claim_cache(a, cache, "blackhole")
    tensor.unlink()
    tensor.parent.rmdir()
    assert case.claim_cache(a, cache, "blackhole") == cache
    tensor.parent.mkdir()
    tensor.touch()
    assert case.claim_cache(a, cache, "blackhole") == cache
    marker = cache / "identity.json"
    identity = marker.read_bytes()

    def reject(root=a, arch="blackhole"):
        with expect_error(case.CACHE_ERROR, "identity mismatch"):
            case.claim_cache(root, cache, arch)
        assert marker.read_bytes() == identity and tensor.exists()

    reject(arch="other")
    reject(b)
    (a / index).write_text(json.dumps({"weight_map": {"one": "weights"}}))
    reject()
    (a / index).write_bytes((b / index).read_bytes())
    before = (a / "weights").stat()
    (a / "weights").write_bytes(b"z")
    os.utime(a / "weights", ns=(before.st_atime_ns, before.st_mtime_ns))
    reject()
    (a / "weights").write_bytes(b"replacement")
    reject()
    marker.write_text("{}")
    with expect_error(case.CACHE_ERROR, "identity mismatch"):
        case.claim_cache(a, cache, "blackhole")


@pytest.mark.parametrize("name", TWO_STAGE_MODELS)
def test_cache_follows_checkpoint_across_mounts(tmp_path, name):
    """A read-only LFS snapshot and a local download of the same revision share weights."""
    case = get_case(name)
    blob = tmp_path / "blobs" / hashlib.sha256(b"shard").hexdigest()
    blob.parent.mkdir()
    blob.write_bytes(b"shard")
    blob.chmod(0o444)
    cache = tmp_path / "cache"
    cache.mkdir()
    for mount in ("snapshot", "local"):
        source = tmp_path / mount
        metadata = source / ".cache/huggingface/download"
        metadata.mkdir(parents=True)
        index = source / "consolidated.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"one": "weights"}}))
        shard = source / "weights"
        if mount == "snapshot":
            shard.symlink_to(blob)
        else:
            shard.write_bytes(blob.read_bytes())
            os.utime(shard, (1, 1))
        for path in (index, shard):
            (metadata / f"{path.name}.metadata").write_text(
                f"{'a'*40}\n{hashlib.sha256(path.read_bytes()).hexdigest()}\n{path.stat().st_mtime + 1}\n"
            )
        case.claim_cache(source, cache, "blackhole")
