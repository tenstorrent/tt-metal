# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of models/demos/gpt_oss/tt/weight_source.py under HF_HUB_OFFLINE=1 (CI, serving containers,
air-gapped hosts): a location that is not in the cache is an error naming the repo, the revision and the `hf download`
command, and nothing is downloaded; other errors are not turned into downloads. No network: the Hub endpoint is an
unreachable local port."""

import os
import subprocess
import sys
import textwrap

import pytest

from models.demos.gpt_oss.tt import weight_source

REPO, REV = "jerrywangTT/gpt-oss-20b-qb2-kgptq", "110a7d8d43e2a0ec9ac12bea3f6b681e2c2d0961"


@pytest.fixture(autouse=True)
def _fresh_resolve():
    weight_source.resolve.cache_clear()
    yield
    weight_source.resolve.cache_clear()


def _offline_env(tmp_path):
    env = dict(os.environ)
    env.update(
        HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "hf"), HF_ENDPOINT="http://127.0.0.1:9", HF_HUB_ETAG_TIMEOUT="2"
    )
    env.pop("HF_HUB_CACHE", None)
    env.pop("HUGGINGFACE_HUB_CACHE", None)
    return env


# a fresh process (huggingface_hub reads HF_HUB_OFFLINE at import) that resolves the location it reads from stdin
_RESOLVE_STDIN = textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("weight_source", sys.argv[1])
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        m.resolve(sys.stdin.read())
    except RuntimeError as e:
        print(e)
    else:
        raise SystemExit("resolve() succeeded offline with an empty cache")
    """
)


@pytest.mark.parametrize(
    "location, command",
    [
        (
            f"hf://{REPO}@{REV}/dense/dense_gptq_device.pt",
            f"hf download {REPO} dense/dense_gptq_device.pt --revision {REV}",
        ),
        (f"hf://{REPO}@{REV}/kgptq_experts", f"hf download {REPO} --revision {REV} --include 'kgptq_experts/*'"),
    ],
)
def test_offline_cache_miss_is_an_error_naming_the_download(tmp_path, location, command):
    """A fresh process (huggingface_hub reads HF_HUB_OFFLINE at import) with an empty cache and no network."""
    proc = subprocess.run(
        [sys.executable, "-c", _RESOLVE_STDIN, weight_source.__file__],
        input=location,
        env=_offline_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    message = proc.stdout
    assert f"{REPO}@{REV}" in message
    assert str(tmp_path / "hf") in message
    assert command in message
    assert not any((tmp_path / "hf").rglob("*.pt")), "nothing may be downloaded offline"


def test_offline_resolve_starts_no_process(monkeypatch, expect_error):
    """The library never overrides HF_HUB_OFFLINE: no child process, whatever _fetch raises."""
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a process was started"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))

    def fetch(repo, revision, path):
        raise RuntimeError("not in the cache")

    monkeypatch.setattr(weight_source, "_fetch", fetch)
    with expect_error(RuntimeError, "not in the cache"):
        weight_source.resolve(f"hf://{REPO}@{REV}/kgptq_experts")


def test_other_errors_are_not_cache_misses(monkeypatch, expect_error):
    """Only huggingface_hub's "not in the local cache" error becomes the download hint; a permission error, say,
    raises as it is."""
    import huggingface_hub

    def denied(*a, **k):
        raise PermissionError("cache not readable")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", denied)
    with expect_error(PermissionError, "not readable"):
        weight_source.resolve(f"hf://{REPO}@{REV}/kgptq_experts")


@pytest.mark.parametrize(
    "location",
    [
        f"hf://o;x/r@{REV}/experts",  # owner
        f"hf://o/r $(x)@{REV}/experts",  # repo name
        f"hf://o/r@{REV}/../experts",  # a ".." part
        f"hf://o/r@{REV}/a b",  # a space
        f"hf://o/r@{REV}/experts;x",
    ],
)
def test_location_must_be_a_plain_repo_and_path(location, expect_error):
    with expect_error(ValueError, ""):
        weight_source.resolve(location)
