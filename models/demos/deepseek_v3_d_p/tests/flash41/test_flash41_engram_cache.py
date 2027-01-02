# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Recover an Engram cache from synthetic safetensors after interrupted writes."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.fixture
def engram_checkpoint(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    name = "layers.1.engram.embed"
    source = {
        name + ".weight": torch.ones(64, 256, dtype=torch.uint8),
        name + ".scale": torch.ones(64, 8, dtype=torch.uint8),
    }
    save_file(source, tmp_path / "table")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(source, "table")}))
    ck = SimpleNamespace(
        root=tmp_path, identity={"revision": "a"}, text={"engram_num_embeddings": [64], "engram_layer_ids": [1]}
    )
    monkeypatch.setattr(tables, "BLOCK_ROWS", 32)
    return ck


def test_engram_cache_resume(tmp_path, monkeypatch, engram_checkpoint, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint

    def interrupt(w, s, out, threads):
        if partial.exists() and partial.stat().st_size:
            raise RuntimeError("interrupted")
        out.fill(1)

    partial = tables.engram_artifact(ck, tmp_path, 1).path.with_suffix(".partial")
    monkeypatch.setattr(tables, "pack_into", interrupt)
    with expect_error(RuntimeError, "interrupted"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = {"revision": "b"}
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = {"revision": "a"}
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(2))
    path = tables.prepare(ck, tmp_path, 1)
    assert path.read_bytes() == bytes([1]) * (32 * 272) + bytes([2]) * (32 * 272)
    manifest = path.with_name(path.name + ".json")
    record = json.loads(manifest.read_text())
    for change in ({"layer": 14}, {"format": "old"}, {"shape": [32, 544]}):
        manifest.write_text(json.dumps(record | change))
        with expect_error(ValueError, "incompatible Flash"):
            tables.prepare(ck, tmp_path, 1)


def test_engram_retry_before_first_block(tmp_path, monkeypatch, engram_checkpoint, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    def fail(*args):
        raise RuntimeError("before first block")

    ck = engram_checkpoint
    monkeypatch.setattr(tables, "pack_into", fail)
    with expect_error(RuntimeError, "before first block"):
        tables.prepare(ck, tmp_path, 1)
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(3))
    path = tables.prepare(ck, tmp_path, 1)
    assert path.read_bytes() == bytes([3]) * (64 * 272)
    assert tables.engram_artifact(ck, tmp_path, 1).verify() == path


@pytest.mark.parametrize("block,short", [(1, False), (2, False), (1, True), (2, True)])
def test_engram_retry_unpublished_append(tmp_path, engram_checkpoint, monkeypatch, expect_error, block, short):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    target = tables.engram_artifact(ck, tmp_path, 1).path
    partial = target.with_suffix(".partial")
    publish = tables.PackedArtifact.publish

    def interrupt(self):
        if self.path == partial and self.shape[0] == block * 32:
            if short:
                # Leave part of the last row in the newly appended block.
                with partial.open("r+b") as out:
                    out.truncate(block * 32 * 272 - 19)
            raise RuntimeError("lost progress")
        publish(self)

    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(7))
    with monkeypatch.context() as patch:
        patch.setattr(tables.PackedArtifact, "publish", interrupt)
        with expect_error(RuntimeError, "lost progress"):
            tables.prepare(ck, tmp_path, 1)
    assert not target.exists()
    assert partial.stat().st_size == block * 32 * 272 - (19 if short else 0)
    ck.identity = {"revision": "other"}
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = {"revision": "a"}
    converted = []

    def pack(w, s, out, threads):
        converted.append(len(w))
        out.fill(7)

    monkeypatch.setattr(tables, "pack_into", pack)
    assert tables.prepare(ck, tmp_path, 1) == target
    assert sum(converted) == (3 - block) * 32  # no conversion of the committed prefix
    assert target.read_bytes() == bytes([7]) * (64 * 272)
    assert tables.engram_artifact(ck, tmp_path, 1).verify() == target


@pytest.mark.parametrize("damage", ["replace", "overwrite"])
def test_engram_rejects_substituted_append(tmp_path, engram_checkpoint, monkeypatch, expect_error, damage):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    target = tables.engram_artifact(ck, tmp_path, 1).path
    partial = target.with_suffix(".partial")

    def fail(w, s, out, threads):
        if partial.stat().st_size:
            raise RuntimeError("lost progress")
        out.fill(7)

    monkeypatch.setattr(tables, "pack_into", fail)
    with expect_error(RuntimeError, "lost progress"):
        tables.prepare(ck, tmp_path, 1)
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(7))
    # A valid-looking partial second block must not hide a changed prefix.
    with partial.open("ab") as out:
        out.write(bytes([7]) * 100)
    if damage == "replace":
        other = tmp_path / "other"
        other.write_bytes(partial.read_bytes())
        other.replace(partial)
    else:
        with partial.open("r+b") as out:
            out.write(b"x")
    before = partial.read_bytes()
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    assert partial.read_bytes() == before and not target.exists()


def test_engram_rejects_shared_partial(tmp_path, engram_checkpoint, expect_error):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    target = tables.engram_artifact(engram_checkpoint, tmp_path, 1).path
    partial = target.with_suffix(".partial")
    unrelated = tmp_path / "unrelated"
    unrelated.touch()
    partial.hardlink_to(unrelated)
    with expect_error(ValueError, "Invalid incomplete table"):
        tables.prepare(engram_checkpoint, tmp_path, 1)
    assert unrelated.read_bytes() == b""
    assert partial.samefile(unrelated) and not target.exists()


@pytest.mark.parametrize("damage", [None, "replace", "overwrite"])
def test_engram_retry_publication(tmp_path, monkeypatch, engram_checkpoint, expect_error, damage):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    artifact = tables.engram_artifact(ck, tmp_path, 1)
    path = artifact.path
    publish = tables.PackedArtifact.publish

    def interrupt(self):
        if self.path == path:
            raise RuntimeError("before final manifest")
        publish(self)

    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(4))
    with monkeypatch.context() as patch:
        patch.setattr(tables.PackedArtifact, "publish", interrupt)
        with expect_error(RuntimeError, "before final manifest"):
            tables.prepare(ck, tmp_path, 1)
    assert path.is_file() and not artifact.manifest.exists()
    ck.identity = {"revision": "other"}
    with expect_error(ValueError, "incompatible Flash"):
        tables.prepare(ck, tmp_path, 1)
    ck.identity = artifact.source
    if damage == "replace":
        other = tmp_path / "replacement"
        other.write_bytes(path.read_bytes())
        other.replace(path)
    elif damage == "overwrite":
        path.write_bytes(bytes([6]) * (64 * 272))

    if damage:
        before = path.read_bytes()
        with expect_error(ValueError, "incompatible Flash"):
            tables.prepare(ck, tmp_path, 1)
        assert path.read_bytes() == before and not artifact.manifest.exists()
    else:

        def unexpected_pack(*args):
            pytest.fail("Renamed, digest-verified data should not be repacked")

        monkeypatch.setattr(tables, "pack_into", unexpected_pack)
        assert tables.prepare(ck, tmp_path, 1) == artifact.verify()
        assert path.read_bytes() == bytes([4]) * (64 * 272)
        # The published manifest witnesses a later tick even on coarse timestamp filesystems.
        assert artifact.manifest.stat().st_ctime_ns > path.stat().st_ctime_ns
        # A subsequent substitution must fail closed, even with the same size.
        path.write_bytes(bytes([5]) * (64 * 272))
        with expect_error(ValueError, "incompatible Flash"):
            tables.prepare(ck, tmp_path, 1)
        assert path.read_bytes() == bytes([5]) * (64 * 272)


def test_engram_packed_bytes():
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41.engram_cache import pack_into

    # E4M3 +/-1 and +/-1.5 at unit E8M0 scale. Each 16-value group shares exponent 127.
    weight = torch.tensor([0x38, 0xB8, 0x3C, 0xBC] * 64, dtype=torch.uint8)[None]
    scales = torch.full((1, 8), 127, dtype=torch.uint8)
    out = np.empty((1, 272), dtype=np.uint8)
    pack_into(weight, scales, out, threads=1)
    assert out[0].tolist() == [127] * 16 + [64, 192, 96, 224] * 64


@pytest.mark.parametrize("wrong", ["weight", "scale"])
def test_engram_rejects_wrong_source_encoding(tmp_path, engram_checkpoint, wrong, expect_error):
    from safetensors.torch import load_file, save_file

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    shard = tmp_path / "table"
    source = load_file(shard)
    name = "layers.1.engram.embed." + wrong
    source[name] = source[name].to(torch.int16)
    save_file(source, shard)
    with expect_error(ValueError, "Expected E4M3 weights and E8M0 scales"):
        tables.prepare(engram_checkpoint, tmp_path, 1)


@pytest.mark.parametrize("fault", ["row-48", "interrupted", "replaced"])
def test_engram_adoption(tmp_path, engram_checkpoint, monkeypatch, expect_error, fault):
    from safetensors.torch import load_file, save_file

    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    ck = engram_checkpoint
    ck.text["engram_num_embeddings"] = [256]
    shard = tmp_path / "table"
    save_file({k: v.repeat(4, 1) for k, v in load_file(shard).items()}, shard)
    artifact = tables.engram_artifact(ck, tmp_path, 1)
    source = tmp_path / "source" / artifact.path.name
    source.parent.mkdir()
    source.write_bytes(bytes([7]) * (256 * 272))
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(7))
    if fault == "row-48":
        with source.open("r+b") as candidate:
            candidate.seek(48 * 272)
            candidate.write(b"x")
        with expect_error(ValueError, "incompatible Flash cache data"):
            tables.prepare(ck, tmp_path, 1, adopt=source.parent)
        assert not artifact.path.exists() and not artifact.manifest.exists()
        return

    def crash(*args):
        raise RuntimeError("before link")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "symlink_to", crash)
        with expect_error(RuntimeError, "before link"):
            tables.prepare(ck, tmp_path, 1, adopt=source.parent)
    assert artifact.manifest.is_file() and not artifact.path.exists()
    if fault == "replaced":
        other = source.with_suffix(".other")
        other.write_bytes(source.read_bytes())
        other.replace(source)
        with expect_error(ValueError, "incompatible Flash cache manifest"):
            tables.prepare(ck, tmp_path, 1, adopt=source.parent)
        assert not artifact.path.exists()
    else:
        assert tables.prepare(ck, tmp_path, 1, adopt=source.parent) == artifact.verify()
        assert artifact.path.samefile(source)


@pytest.mark.parametrize("state", ["completed-block", "torn-append", "unpublished-rename"])
def test_engram_recover_legacy_manifest(tmp_path, engram_checkpoint, monkeypatch, state):
    from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import engram_cache as tables

    target = tables.engram_artifact(engram_checkpoint, tmp_path, 1)
    rows = 64 if state == "unpublished-rename" else 32
    partial = replace(target, path=target.path.with_suffix(".partial"), shape=(rows, 272))
    partial.path.write_bytes(bytes([7]) * (rows * 272))
    partial.publish()  # Previous-format progress has file generation only.
    if state == "unpublished-rename":
        partial.path.replace(target.path)
    elif state == "torn-append":
        with partial.path.open("ab") as out:
            out.write(bytes([7]))
    monkeypatch.setattr(tables, "pack_into", lambda w, s, out, threads: out.fill(7))
    assert tables.prepare(engram_checkpoint, tmp_path, 1) == target.verify()
    assert target.path.read_bytes() == bytes([7]) * (64 * 272)
