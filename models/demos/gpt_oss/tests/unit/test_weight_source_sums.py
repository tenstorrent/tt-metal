# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks that tt/weight_source.py checks each file of a Hub location against the SHA256SUMS file of the same
revision: a matching file loads (and is hashed once), a changed or unlisted file is an error. The Hub is a local
directory; huggingface_hub's download functions are faked as the cache behaves: a snapshot holds only the files the
call fetched (allow_patterns), as links to the Hub's files."""

import fnmatch
import hashlib
import os

import huggingface_hub
import pytest

from models.demos.gpt_oss.tt import weight_source

REPO, REV = "owner/weights", "0" * 40


@pytest.fixture
def hub(tmp_path, monkeypatch):
    root = tmp_path / "snapshot"
    files = {"dense/dense.pt": b"dense weights", "experts/layer_0.pt": b"layer 0", "experts/layer_1.pt": b"layer 1"}
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    sums = "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items())
    (root / "SHA256SUMS").write_text(sums)

    cache = tmp_path / "cache"

    def names():  # the repo's files now (a test may add one)
        return [str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()]

    def fetch(name):
        (cache / name).parent.mkdir(parents=True, exist_ok=True)
        if not (cache / name).exists():
            os.symlink(root / name, cache / name)

    def hf_hub_download(repo, path, revision):
        assert (repo, revision) == (REPO, REV)
        assert path in names(), f"{path} is not a file in the repo"
        fetch(path)
        return str(cache / path)

    def snapshot_download(repo, revision, allow_patterns=None):
        assert (repo, revision) == (REPO, REV)
        for name in names():
            if allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns):
                fetch(name)
        cache.mkdir(exist_ok=True)
        return str(cache)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setenv("GPT_OSS_WEIGHT_CHECK_DIR", str(tmp_path / "verified"))
    weight_source.resolve.cache_clear()
    yield root, cache
    weight_source.resolve.cache_clear()


def test_matching_files_load(hub):
    _, cache = hub
    assert weight_source.resolve(f"hf://{REPO}@{REV}/dense/dense.pt") == str(cache / "dense/dense.pt")
    assert weight_source.resolve(f"hf://{REPO}@{REV}/experts") == str(cache / "experts")


def test_sums_file_is_fetched_as_a_file(hub, monkeypatch):
    """SHA256SUMS has no file suffix: it is fetched alone, not as a directory of that name (CI run 47957038152)."""
    calls = []
    real = huggingface_hub.snapshot_download
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda *a, **k: calls.append(k.get("allow_patterns")) or real(*a, **k)
    )
    weight_source.resolve(f"hf://{REPO}@{REV}/dense/dense.pt")
    weight_source.resolve(f"hf://{REPO}@{REV}/experts")
    assert calls == [["experts/*"]]


def test_changed_file_is_an_error(hub, expect_error):
    root, _ = hub
    (root / "experts/layer_1.pt").write_bytes(b"something else")
    with expect_error(ValueError, "does not match SHA256SUMS"):
        weight_source.resolve(f"hf://{REPO}@{REV}/experts")


def test_unlisted_file_is_an_error(hub, expect_error):
    root, _ = hub
    (root / "experts/layer_2.pt").write_bytes(b"not in the sums")
    with expect_error(ValueError, "not listed"):
        weight_source.resolve(f"hf://{REPO}@{REV}/experts")


def test_hashed_once(hub, monkeypatch, expect_error):
    weight_source.resolve(f"hf://{REPO}@{REV}/dense/dense.pt")
    weight_source.resolve.cache_clear()
    calls = []
    real = hashlib.sha256
    monkeypatch.setattr(hashlib, "sha256", lambda *a: calls.append(1) or real(*a))
    weight_source.resolve(f"hf://{REPO}@{REV}/dense/dense.pt")
    assert not calls, "a checked file (same size and mtime) is not hashed again"
    root, _ = hub
    (root / "dense/dense.pt").write_bytes(b"dense weights!")  # changed after the check: hashed again, and fails
    weight_source.resolve.cache_clear()
    with expect_error(ValueError, "does not match"):
        weight_source.resolve(f"hf://{REPO}@{REV}/dense/dense.pt")


def test_local_paths_are_not_checked(tmp_path):
    assert weight_source.resolve(str(tmp_path)) == str(tmp_path)
